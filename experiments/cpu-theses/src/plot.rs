//! Minimal inline-SVG line charts for a dark page.

/// One line series.
pub struct Series {
    pub name: String,
    pub color: String,
    pub pts: Vec<(f64, f64)>,
    pub dashed: bool,
}

/// High-contrast palette for a dark background.
pub const PALETTE: [&str; 16] = [
    "#ffffff", "#ff6b6b", "#4dd0e1", "#ffd54f", "#81c784", "#ba68c8", "#ff9e40", "#90caf9", "#f48fb1", "#c5e1a5", "#bcaaa4", "#e6ee9c", "#a1887f", "#80deea", "#ffab91", "#dce775",
];

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

fn fmt_tick(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".into()
    } else if a >= 1e4 || a < 1e-2 {
        format!("{:.1e}", v)
    } else if a >= 100.0 {
        format!("{:.0}", v)
    } else {
        format!("{:.3}", v).trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Render a line chart; points are sorted by x before drawing. Non-finite values are skipped.
pub fn line_chart(title: &str, xlabel: &str, ylabel: &str, series: &[Series], logy: bool) -> String {
    let w = 900.0;
    let h = f64::max(420.0, 60.0 + series.len() as f64 * 18.0);
    let (ml, mr, mt, mb) = (80.0, 260.0, 36.0, 52.0);
    let tf = |y: f64| if logy { y.max(1e-300).log10() } else { y };
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for s in series {
        for &(x, y) in &s.pts {
            if x.is_finite() && y.is_finite() && (!logy || y > 0.0) {
                xs.push(x);
                ys.push(tf(y));
            }
        }
    }
    if xs.is_empty() {
        return format!("<p>(no data for {})</p>", esc(title));
    }
    let (mut x0, mut x1) = (xs.iter().cloned().fold(f64::MAX, f64::min), xs.iter().cloned().fold(f64::MIN, f64::max));
    let (mut y0, mut y1) = (ys.iter().cloned().fold(f64::MAX, f64::min), ys.iter().cloned().fold(f64::MIN, f64::max));
    if x1 <= x0 {
        x1 = x0 + 1.0;
        x0 -= 1.0;
    }
    if y1 <= y0 {
        y1 = y0 + 1.0;
        y0 -= 1.0;
    }
    let pad = (y1 - y0) * 0.05;
    y0 -= pad;
    y1 += pad;
    let pw = w - ml - mr;
    let ph = h - mt - mb;
    let px = |x: f64| ml + (x - x0) / (x1 - x0) * pw;
    let py = |y: f64| mt + ph - (y - y0) / (y1 - y0) * ph;
    let mut o = String::new();
    o += &format!(
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='100%' style='max-width:{w}px;background:#15171c;border:1px solid #333;border-radius:6px'>"
    );
    o += &format!("<text x='{}' y='22' fill='#fff' font-size='15' font-weight='bold'>{}</text>", ml, esc(title));
    for k in 0..=5 {
        let fy = y0 + (y1 - y0) * k as f64 / 5.0;
        let yy = py(fy);
        let lab = if logy { fmt_tick(10f64.powf(fy)) } else { fmt_tick(fy) };
        o += &format!("<line x1='{ml}' x2='{}' y1='{yy:.1}' y2='{yy:.1}' stroke='#2c2f36'/>", ml + pw);
        o += &format!("<text x='{}' y='{:.1}' fill='#ddd' font-size='11' text-anchor='end'>{}</text>", ml - 6.0, yy + 4.0, lab);
        let fx = x0 + (x1 - x0) * k as f64 / 5.0;
        let xx = px(fx);
        o += &format!("<line x1='{xx:.1}' x2='{xx:.1}' y1='{mt}' y2='{}' stroke='#2c2f36'/>", mt + ph);
        o += &format!("<text x='{xx:.1}' y='{}' fill='#ddd' font-size='11' text-anchor='middle'>{}</text>", mt + ph + 16.0, fmt_tick(fx));
    }
    o += &format!("<rect x='{ml}' y='{mt}' width='{pw}' height='{ph}' fill='none' stroke='#666'/>");
    o += &format!("<text x='{}' y='{}' fill='#eee' font-size='12' text-anchor='middle'>{}</text>", ml + pw / 2.0, h - 10.0, esc(xlabel));
    o += &format!(
        "<text x='16' y='{}' fill='#eee' font-size='12' text-anchor='middle' transform='rotate(-90 16 {})'>{}{}</text>",
        mt + ph / 2.0,
        mt + ph / 2.0,
        esc(ylabel),
        if logy { " (log)" } else { "" }
    );
    for (i, s) in series.iter().enumerate() {
        let mut pts: Vec<(f64, f64)> = s.pts.iter().cloned().filter(|&(x, y)| x.is_finite() && y.is_finite() && (!logy || y > 0.0)).collect();
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        if !pts.is_empty() {
            let d: Vec<String> = pts.iter().map(|&(x, y)| format!("{:.1},{:.1}", px(x), py(tf(y)))).collect();
            o += &format!(
                "<polyline fill='none' stroke='{}' stroke-width='2' {} points='{}'/>",
                s.color,
                if s.dashed { "stroke-dasharray='6 4'" } else { "" },
                d.join(" ")
            );
            if pts.len() <= 12 {
                for &(x, y) in &pts {
                    o += &format!("<circle cx='{:.1}' cy='{:.1}' r='3' fill='{}'/>", px(x), py(tf(y)), s.color);
                }
            }
        }
        let ly = mt + 8.0 + i as f64 * 18.0;
        let lx = ml + pw + 14.0;
        o += &format!(
            "<line x1='{lx}' x2='{}' y1='{ly}' y2='{ly}' stroke='{}' stroke-width='3' {}/>",
            lx + 22.0,
            s.color,
            if s.dashed { "stroke-dasharray='6 4'" } else { "" }
        );
        o += &format!("<text x='{}' y='{}' fill='#eee' font-size='11'>{}</text>", lx + 28.0, ly + 4.0, esc(&s.name));
    }
    o += "</svg>";
    o
}
