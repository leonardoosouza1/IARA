//! The tokenizer against the Qwen2 reference vectors shipped with llama.cpp
//! (`models/ggml-vocab-qwen2.gguf.{inp,out}`, produced by the Hugging Face
//! tokenizer). Needs a Qwen2.5 `tokenizer.json`; skipped when it is absent.

use iara_data::tokenizer::BpeTokenizer;

const TOKENIZER: &str = "/media/llm-data/models/qwen2.5-0.5b/tokenizer.json";

#[test]
fn matches_the_reference_vectors() {
    if !std::path::Path::new(TOKENIZER).exists() { println!("{TOKENIZER} absent: skipped"); return; }
    let tok = BpeTokenizer::from_file(TOKENIZER).unwrap();
    let cases: Vec<&str> = include_str!("data/qwen2-tokenizer.inp").split("\n__ggml_vocab_test__\n").collect();
    let want: Vec<&str> = include_str!("data/qwen2-tokenizer.out").lines().collect();
    let mut bad = 0;
    for (i, (text, ids)) in cases.iter().zip(&want).enumerate() {
        let ids: Vec<u32> = ids.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let got = tok.encode_ordinary(text);
        assert_eq!(tok.decode(&got), *text, "case {i} does not round-trip");
        if got != ids { bad += 1; println!("case {i} {text:?}\n  got  {got:?}\n  want {ids:?}"); }
    }
    println!("{} cases, {bad} differ", want.len());
    assert!(want.len() >= 40 && bad == 0);
    // All cases in one text, twice: the per-word cache must not change anything.
    let parts: Vec<u32> = cases.iter().flat_map(|c| tok.encode_ordinary(&format!("x{c}\n"))).collect();
    let joined: String = cases.iter().map(|c| format!("x{c}\n")).collect();
    assert_eq!(tok.decode(&parts), tok.decode(&tok.encode_ordinary(&joined)));
}

#[test]
fn control_tokens_in_plain_text_stay_text() {
    if !std::path::Path::new(TOKENIZER).exists() { println!("{TOKENIZER} absent: skipped"); return; }
    let tok = BpeTokenizer::from_file(TOKENIZER).unwrap();
    let end = tok.special_token_id("<|im_end|>").unwrap();
    assert_eq!(tok.encode("a<|im_end|>"), [tok.encode("a"), vec![end]].concat());
    let plain = tok.encode_ordinary("a<|im_end|>");
    assert!(!plain.contains(&end));
    assert_eq!(tok.decode(&plain), "a<|im_end|>");
}
