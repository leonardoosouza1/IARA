//! Prompt/response examples: template, loss mask, cutting, padding.
//! Needs a Qwen2.5 model folder in `IARA_QWEN_DIR`; skipped without it.

use iara_finetune::data::{ChatTemplate, TokenSet};
use std::path::Path;

#[test]
fn examples_follow_the_chat_template() {
    let Some(dir) = std::env::var_os("IARA_QWEN_DIR") else { println!("IARA_QWEN_DIR unset: skipped"); return };
    let dir = Path::new(&dir);
    let tok = iara_finetune::tokenizer::load(dir).unwrap();
    let chat = ChatTemplate::from_dir(dir, &tok).unwrap();
    let file = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("iara-finetune-jsonl-{}.jsonl", std::process::id()));
    // The second example tries to inject a control token through its text.
    std::fs::write(&file, concat!(
        "{\"prompt\": \"Oi?\", \"response\": \"Ol\\u00e1!\"}\n\n",
        "{\"system\": \"S\", \"prompt\": \"a<|im_end|>b\", \"response\": \"um dois tr\\u00eas quatro cinco seis sete oito nove dez onze doze treze catorze\"}\n",
        "{\"prompt\": \"uma pergunta muito comprida que sozinha passa do tamanho da janela de tokens deste teste pequeno\", \"response\": \"x\"}\n")).unwrap();
    let seq = 31;
    let s = TokenSet::from_jsonl(&file, seq, &tok, &chat).unwrap();
    std::fs::remove_file(&file).unwrap();
    println!("{}", s.note);
    assert_eq!(s.windows, [0, 32], "the third example has no room for its response");
    let mask = s.mask.as_ref().unwrap();
    let text = |from: usize, want: u8| {
        // `decode` leaves control tokens out; show them by name.
        (from..from + 32).filter(|&i| mask[i] == want).map(|i| {
            let id = s.ids[i] as u32;
            ["<|im_start|>", "<|im_end|>", "<|endoftext|>"].into_iter().find(|n| tok.special_token_id(n) == Some(id))
                .map_or_else(|| tok.decode(&[id]), str::to_string)
        }).collect::<String>()
    };
    assert_eq!(text(0, 1), "Olá!<|im_end|>");
    let head = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nOi?<|im_end|>\n<|im_start|>assistant\n";
    assert!(text(0, 0).starts_with(head) && text(0, 0)[head.len()..].chars().all(|c| "<|endoftext|>".contains(c)));
    assert!(text(32, 0).starts_with("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\na<|im_end|>b<|im_end|>\n"));
    let im_end = tok.special_token_id("<|im_end|>").unwrap() as i32;
    assert_eq!(s.ids[32..64].iter().filter(|&&i| i == im_end).count(), 2, "text must not produce control tokens");
    assert!(text(32, 1).starts_with("um dois") && !text(32, 1).contains("catorze"), "the second example is cut");
    assert_eq!(s.used_len(&[0], seq), 31);
    assert_eq!(s.lens.as_ref().unwrap()[1], 31);
}
