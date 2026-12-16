//! Loading Hugging Face weights, and saving adapters and merged models.
//!
//! # Adapter directory
//!
//! The PEFT layout, so that other tools can read it:
//!
//! - `adapter_model.safetensors`, F32, two tensors per adapted projection:
//!   `base_model.model.model.layers.{i}.{self_attn|mlp}.{proj}.lora_A.weight` `[rank, in]` and
//!   `....lora_B.weight` `[out, rank]` (row-major);
//! - `adapter_config.json` with `r`, `lora_alpha`, `target_modules` and
//!   `base_model_name_or_path`.
//!
//! The adapted weight is `W + (lora_alpha / r) * lora_B @ lora_A`, where `W` is
//! the Hugging Face `[out, in]` matrix. No bias is trained, there is no
//! dropout, and `use_rslora` / `use_dora` are false.
//!
//! # Merged model directory
//!
//! A complete Hugging Face directory (`model.safetensors`, `config.json`,
//! tokenizer files) that `iara serve` and other runtimes load directly.

use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use iara_ckpt::safetensors::{SafetensorsFile, SfDType};
use iara_hip::dispatch::GpuContext;
use iara_train::{HfLoader, HfModelConfig};

use crate::arch::{proj_path, Arch, TensorPlace, PROJ};
use crate::half::{f16_to_f32, f32_to_f16};
use crate::json::{quote, Json};
use crate::model::{LoraSpec, Method, Options, QwenModel};

/// Elements converted and copied at a time while loading and saving.
const CHUNK: usize = 1 << 22;

fn io<T>(path: &Path, r: std::io::Result<T>) -> Result<T, String> {
    r.map_err(|e| format!("{}: {e}", path.display()))
}

/// The safetensors shards of a Hugging Face directory.
pub struct HfWeights {
    shards: Vec<SafetensorsFile>,
}

impl HfWeights {
    /// Memory-map every shard of `dir`.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let files = HfLoader::new(&dir.to_string_lossy()).and_then(|l| l.shard_files()).map_err(|e| e.to_string())?;
        let shards = files.iter().map(|f| SafetensorsFile::open(Path::new(f)).map_err(|e| format!("{f}: {e}")))
            .collect::<Result<_, _>>()?;
        Ok(Self { shards })
    }

    /// Visit a tensor as F32 in chunks: `f(first element, values)`.
    fn read(&self, t: &TensorPlace, mut f: impl FnMut(usize, &mut [f32]) -> Result<(), String>) -> Result<(), String> {
        let shard = self.shards.iter().find(|s| s.tensor_info(&t.name).is_ok()).ok_or_else(|| format!("tensor {} not found", t.name))?;
        let info = shard.tensor_info(&t.name).map_err(|e| e.to_string())?;
        if info.shape != t.shape { return Err(format!("{}: shape {:?}, expected {:?}", t.name, info.shape, t.shape)); }
        let raw = shard.tensor_data(&t.name).map_err(|e| e.to_string())?;
        let es = info.dtype.element_size();
        let mut buf = Vec::with_capacity(CHUNK.min(raw.len() / es));
        for (i, c) in raw.chunks(CHUNK * es).enumerate() {
            buf.clear();
            match info.dtype {
                SfDType::F32 => buf.extend(c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))),
                SfDType::BF16 => buf.extend(c.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))),
                SfDType::F16 => buf.extend(c.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))),
            }
            f(i * CHUNK, &mut buf)?;
        }
        Ok(())
    }
}

/// Shapes of the model in a Hugging Face directory.
pub fn read_arch(dir: &Path) -> Result<Arch, String> {
    Arch::from_hf(&HfModelConfig::from_file(&dir.join("config.json").to_string_lossy()).map_err(|e| e.to_string())?)
}

/// Build a model from a Hugging Face directory. Adapters start at zero effect.
pub fn load_model(dir: &Path, opts: Options, seed: u64, gpu: &mut GpuContext) -> Result<QwenModel, String> {
    let arch = read_arch(dir)?;
    let weights = HfWeights::open(dir)?;
    let mut m = QwenModel::new(arch.clone(), opts, gpu)?;
    for t in arch.tensors() {
        weights.read(&t, |o, v| m.upload_weights(t.vector, t.off + o, v, gpu).map_err(|e| format!("{}: {e}", t.name)))?;
    }
    m.init_adapters(seed, gpu)?;
    Ok(m)
}

// ── Streaming safetensors writer ────────────────────────────────────

/// Element type of a saved file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveType {
    /// Exact.
    F32,
    /// Half the size; rounds each merged weight to 8 significant bits.
    BF16,
    /// Half the size; rounds each merged weight to 11 significant bits.
    F16,
}

impl SaveType {
    /// Parse `f32`, `bf16` or `f16`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s { "f32" => Ok(Self::F32), "bf16" => Ok(Self::BF16), "f16" => Ok(Self::F16), _ => Err(format!("unknown element type '{s}' (f32, bf16, f16)")) }
    }

    fn sf(self) -> SfDType {
        match self { Self::F32 => SfDType::F32, Self::BF16 => SfDType::BF16, Self::F16 => SfDType::F16 }
    }

    fn torch(self) -> &'static str {
        match self { Self::F32 => "float32", Self::BF16 => "bfloat16", Self::F16 => "float16" }
    }
}

/// Writes tensors one after another without holding the file in memory.
struct Writer {
    out: BufWriter<std::fs::File>,
    tmp: PathBuf,
    path: PathBuf,
    ty: SaveType,
    left: usize,
}

impl Writer {
    fn new(path: &Path, ty: SaveType, tensors: &[(String, Vec<usize>)]) -> Result<Self, String> {
        let es = ty.sf().element_size();
        let mut h = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
        let mut off = 0;
        for (name, shape) in tensors {
            let end = off + shape.iter().product::<usize>() * es;
            h += &format!(",{}:{{\"dtype\":\"{}\",\"shape\":{shape:?},\"data_offsets\":[{off},{end}]}}", quote(name), ty.sf().as_str());
            off = end;
        }
        h.push('}');
        while h.len() % 8 != 0 { h.push(' '); }
        let tmp = path.with_extension("safetensors.tmp");
        let mut out = BufWriter::with_capacity(1 << 20, io(&tmp, std::fs::File::create(&tmp))?);
        io(&tmp, out.write_all(&(h.len() as u64).to_le_bytes()).and_then(|_| out.write_all(h.as_bytes())))?;
        Ok(Self { out, tmp, path: path.to_path_buf(), ty, left: off / es })
    }

    fn put(&mut self, v: &[f32]) -> Result<(), String> {
        let bytes: Vec<u8> = match self.ty {
            SaveType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            SaveType::BF16 => v.iter().flat_map(|x| iara_tensor::dtype::f32_to_bf16_rne(*x).to_le_bytes()).collect(),
            SaveType::F16 => v.iter().flat_map(|x| f32_to_f16(*x).to_le_bytes()).collect(),
        };
        self.left = self.left.checked_sub(v.len()).ok_or("internal error: too many elements written")?;
        io(&self.tmp, self.out.write_all(&bytes))
    }

    fn finish(mut self) -> Result<(), String> {
        if self.left != 0 { return Err(format!("internal error: {} elements missing", self.left)); }
        io(&self.tmp, self.out.flush().and_then(|_| self.out.get_ref().sync_all()))?;
        io(&self.path, std::fs::rename(&self.tmp, &self.path))
    }
}

// ── Adapters ────────────────────────────────────────────────────────

fn adapter_name(layer: usize, proj: usize, which: char) -> String {
    format!("base_model.model.model.layers.{layer}.{}.lora_{which}.weight", proj_path(PROJ[proj]))
}

/// Write the adapter directory (see the module documentation).
pub fn save_adapter(m: &QwenModel, base: &str, dir: &Path, gpu: &mut GpuContext) -> Result<(), String> {
    let spec = m.lora().ok_or("not a LoRA model")?.clone();
    io(dir, std::fs::create_dir_all(dir))?;
    let w = m.read_trainable(gpu)?;
    let r = spec.rank;
    let ts = m.adapter_tensors();
    let names: Vec<_> = ts.iter().flat_map(|t| [
        (adapter_name(t.layer, t.proj, 'A'), vec![r, t.inp]), (adapter_name(t.layer, t.proj, 'B'), vec![t.out, r]),
    ]).collect();
    let mut f = Writer::new(&dir.join("adapter_model.safetensors"), SaveType::F32, &names)?;
    for t in &ts {
        f.put(&w[t.a..t.a + r * t.inp])?;
        for row in 0..t.out { f.put(&w[t.b + row * t.b_stride..][..r])?; }
    }
    f.finish()?;
    let targets: Vec<String> = spec.target_names().iter().map(|n| quote(n)).collect();
    let cfg = format!("{{\n  \"peft_type\": \"LORA\",\n  \"task_type\": \"CAUSAL_LM\",\n  \"base_model_name_or_path\": {},\n  \"r\": {r},\n  \"lora_alpha\": {},\n  \"target_modules\": [{}],\n  \"lora_dropout\": 0.0,\n  \"bias\": \"none\",\n  \"fan_in_fan_out\": false,\n  \"use_rslora\": false,\n  \"use_dora\": false,\n  \"inference_mode\": true\n}}\n",
        quote(base), spec.alpha, targets.join(", "));
    let path = dir.join("adapter_config.json");
    io(&path, std::fs::write(&path, cfg))
}

/// LoRA hyper-parameters and base directory of an adapter directory.
pub fn read_adapter_config(dir: &Path) -> Result<(LoraSpec, String), String> {
    let path = dir.join("adapter_config.json");
    let j = Json::parse(&io(&path, std::fs::read_to_string(&path))?).map_err(|e| format!("{}: {e}", path.display()))?;
    for k in ["use_rslora", "use_dora", "fan_in_fan_out"] {
        if j.get(k) == Some(&Json::Bool(true)) { return Err(format!("{}: {k} is not supported", path.display())); }
    }
    let num = |k: &str| j.get(k).and_then(|v| v.as_f64()).ok_or_else(|| format!("{}: missing {k}", path.display()));
    let names: Vec<&str> = j.get("target_modules").and_then(|v| v.as_arr()).ok_or("missing target_modules")?.iter().filter_map(|v| v.as_str()).collect();
    let spec = LoraSpec { rank: num("r")? as usize, alpha: num("lora_alpha")? as f32, targets: LoraSpec::parse_targets(&names.join(","))? };
    Ok((spec, j.get("base_model_name_or_path").and_then(|v| v.as_str()).unwrap_or("").to_string()))
}

/// Load saved adapters into a model built with the same [`LoraSpec`].
pub fn load_adapter(m: &mut QwenModel, dir: &Path, gpu: &mut GpuContext) -> Result<(), String> {
    let (spec, _) = read_adapter_config(dir)?;
    if m.lora() != Some(&spec) { return Err(format!("adapter {spec:?} does not match the model {:?}", m.lora())); }
    let path = dir.join("adapter_model.safetensors");
    let f = SafetensorsFile::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let hf = HfWeights { shards: vec![f] };
    let mut w = vec![0.0f32; m.trainable_len()];
    let r = spec.rank;
    for t in m.adapter_tensors() {
        let place = |which, shape| TensorPlace { name: adapter_name(t.layer, t.proj, which), shape, vector: false, off: 0 };
        hf.read(&place('A', vec![r, t.inp]), |o, v| { w[t.a + o..][..v.len()].copy_from_slice(v); Ok(()) })?;
        hf.read(&place('B', vec![t.out, r]), |o, v| {
            for (i, x) in v.iter().enumerate() { let e = o + i; w[t.b + e / r * t.b_stride + e % r] = *x; }
            Ok(())
        })?;
    }
    m.write_trainable(&w, gpu)
}

// ── Merged model ────────────────────────────────────────────────────

/// Write a complete Hugging Face directory with the adapters merged in (or the
/// fully trained weights). `base` supplies the config, the tokenizer files and,
/// for LoRA, the original weights.
pub fn save_merged(m: &QwenModel, base: &Path, dir: &Path, ty: SaveType, gpu: &mut GpuContext) -> Result<(), String> {
    io(dir, std::fs::create_dir_all(dir))?;
    let same = std::fs::canonicalize(base).ok().is_some_and(|b| std::fs::canonicalize(dir).ok() == Some(b));
    if same { return Err("refusing to overwrite the base model".into()); }
    let tensors = m.arch.tensors();
    let names: Vec<_> = tensors.iter().map(|t| (t.name.clone(), t.shape.clone())).collect();
    let mut f = Writer::new(&dir.join("model.safetensors"), ty, &names)?;
    let adapters = m.adapter_tensors();
    let hf = if m.lora().is_some() { Some(HfWeights::open(base)?) } else { None };
    for t in &tensors {
        match &hf {
            Some(hf) => {
                let delta = match adapters.iter().find(|a| t.name == format!("model.layers.{}.{}.weight", a.layer, proj_path(PROJ[a.proj]))) {
                    Some(a) => Some(m.adapter_delta(a, gpu)?),
                    None => None,
                };
                hf.read(t, |o, v| {
                    if let Some(d) = &delta { for (x, d) in v.iter_mut().zip(&d[o..]) { *x += d; } }
                    f.put(v)
                })?;
            }
            None => {
                let n: usize = t.shape.iter().product();
                let mut buf = vec![0.0f32; CHUNK.min(n)];
                for o in (0..n).step_by(CHUNK) {
                    let c = &mut buf[..CHUNK.min(n - o)];
                    m.read_weights(t.vector, t.off + o, c, gpu)?;
                    f.put(c)?;
                }
            }
        }
    }
    f.finish()?;
    for name in ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "vocab.json", "merges.txt"] {
        let src = base.join(name);
        if src.exists() { io(&src, std::fs::copy(&src, dir.join(name)))?; }
    }
    // config.json: only the element type changes.
    let src = base.join("config.json");
    let cfg: String = io(&src, std::fs::read_to_string(&src))?.lines().map(|l| {
        if l.trim_start().starts_with("\"torch_dtype\"") { format!("  \"torch_dtype\": \"{}\",\n", ty.torch()) } else { format!("{l}\n") }
    }).collect();
    let dst = dir.join("config.json");
    io(&dst, std::fs::write(&dst, cfg))
}

/// Merge a saved adapter into its base model, using the GPU only for `B @ A`.
pub fn merge_adapter(base: &Path, adapter: &Path, dir: &Path, ty: SaveType, gpu: &mut GpuContext) -> Result<(), String> {
    let (spec, _) = read_adapter_config(adapter)?;
    let opts = Options {
        method: Method::Lora(spec), precision: crate::model::Precision::F16, batch: 1, seq: 32, logit_rows: 1,
        stored_layers: Some(0), budget: 0.8,
    };
    let mut m = load_model(base, opts, 0, gpu)?;
    load_adapter(&mut m, adapter, gpu)?;
    save_merged(&m, base, dir, ty, gpu)
}
