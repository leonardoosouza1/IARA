//! Builds the table of the adaptive and random block boundaries from TRAINING text.
//! Usage: surprise_table TRAINING_TEXT OUT [MEGABYTES = 64] [WINDOW = 4096]
use iara_brasa::side::{count_blocks, Cut};
use iara_brasa::surprise::SurpriseTable;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(a.len() > 2, "usage: surprise_table TRAINING_TEXT OUT [MEGABYTES [WINDOW]]");
    let (mb, t) = (a.get(3).map_or(64, |x| x.parse().expect("megabytes")), a.get(4).map_or(4096, |x| x.parse().expect("window")));
    let mut text = Vec::new();
    std::io::Read::read_to_end(&mut std::io::Read::take(std::fs::File::open(&a[1]).expect("training text"), mb << 20), &mut text).expect("training text");
    let s = SurpriseTable::build(&text, t);
    s.save(std::path::Path::new(&a[2])).expect("write");
    println!("{} bytes of {} | {} contexts | blocks per 4096 bytes: fixed {:.1}, adaptive {:.1}, random {:.1} | rise above {:.3} bits",
        text.len(), a[1], s.contexts(), s.rates[0], s.rates[1], s.rates[2], s.rise as f64 / 4096.0);
    // The garimpo threshold sqrt(2 ln p), for comparison.
    let k = (2.0 * (t as f64).ln()).sqrt();
    println!("a rise above {k:.2} standard deviations (garimpo, p = {t}) happens in {:.5} of the positions", s.share_above(&text[..1 << 20], k));
    let show = &text[text.len() / 2..][..400];
    for cut in [Cut::Fixed, Cut::Adaptive, Cut::Random] {
        let mut out = Vec::new();
        for e in 1..=show.len() {
            out.push(show[e - 1]);
            if count_blocks(&show[..e], cut, Some(&s)) > count_blocks(&show[..e - 1], cut, Some(&s)) { out.push(b'|'); }
        }
        println!("--- {cut:?}\n{}", String::from_utf8_lossy(&out).replace('\n', "/"));
    }
}
