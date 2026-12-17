//! Marks the bytes of held-out texts that lie inside a passage of LENGTH bytes that also
//! occurs in the training text: OUT/<name>.shared, one byte 0 or 1 per byte.
//! Usage: shared_text TRAINING_TEXT LENGTH OUT HELD_OUT...
fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 4, "usage: shared_text TRAINING_TEXT LENGTH OUT HELD_OUT...");
    let held: Vec<Vec<u8>> = a[4..].iter().map(|p| std::fs::read(p).expect("held-out text")).collect();
    let text = std::fs::File::open(&a[1]).expect("training text");
    let len = a[2].parse().expect("length");
    let marks = iara_brasa::hippo::shared_bytes(&held.iter().map(|h| &h[..]).collect::<Vec<_>>(), len, text).expect("training text");
    for (p, m) in a[4..].iter().zip(marks) {
        let name = p.rsplit('/').next().unwrap_or(p);
        std::fs::write(format!("{}/{name}.shared", a[3]), &m).expect("marks");
        println!("{name}: {:.2} % of {} bytes lie in {len}-byte passages of {}", 100.0 * m.iter().map(|x| *x as f64).sum::<f64>() / m.len() as f64, m.len(), a[1]);
    }
}
