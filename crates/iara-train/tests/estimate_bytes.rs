//! `ModelBuffers::estimate_bytes` is what `alloc_from_pool` takes from the pool.
//! CPU only.

use iara_nn::transformer::Layout;
use iara_tensor::DType;
use iara_train::ModelBuffers;

/// Independent count, field by field, of the 32 tensors `ModelBuffers::alloc`
/// creates (two of them, `k_buf` and `v_buf`, have the key/value width).
fn field_sum(n: usize, l: &Layout, el: usize) -> usize {
    let (d, ff, v) = (l.d_model, l.d_ff, l.vocab_size);
    let q = l.n_heads * l.d_head();
    let kv = l.n_kv_heads * l.d_head();
    let scores = l.n_heads * n * n;
    let pad = |e: usize| (e * el).next_multiple_of(256);
    let forward = [
        n * d, n * d, n * d, n, n,                 // x, residual, norm_out, norm_mean, norm_rstd
        n * q, n * kv, n * kv, n * q, n * q, n * q, // q_buf, k_buf, v_buf, k_exp, v_exp, attn_buf
        scores,                                     // attn_scores
        n * ff, n * ff, n * ff, n * ff, n * ff,     // mlp_hidden, pre_act, gate, up, gate_pre_act
        n * v, n, 1,                                // logits, loss_buf, loss_scalar
    ];
    let backward = [
        n * d, n * d, n * d,                        // dx, d_residual, d_norm
        n * q, n * q, n * q, n * q,                 // d_q, d_k, d_v, d_attn
        scores,                                     // d_scores
        n * ff, n * ff, n * ff,                     // d_mlp_hidden, d_mlp_gate, d_mlp_up
        n * v,                                      // d_logits
    ];
    forward.iter().chain(&backward).map(|&e| pad(e)).sum()
}

#[test]
fn estimate_counts_two_key_value_tensors_and_the_alignment() {
    let layout = Layout { n_layers: 2, d_model: 896, n_heads: 14, n_kv_heads: 2, d_ff: 4864, vocab_size: 151_936, max_seq_len: 2048 };
    for seq in [1usize, 7, 64] {
        let want = field_sum(seq, &layout, 4);
        let got = ModelBuffers::estimate_bytes(1, seq, &layout, DType::F32);
        assert_eq!(got, want, "seq {seq}: estimate {got} bytes, the 32 tensors take {want}");
    }
}
