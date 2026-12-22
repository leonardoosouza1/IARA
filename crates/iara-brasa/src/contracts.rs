//! Host-side contracts of the BRASA model that depend only on sizes and
//! offsets, so that the property tests run them on the CPU
//! (`docs/CONTRACTS.md`, iara-brasa).

use std::collections::HashSet;

use iara_nn::param::Param;

/// Where one parameter lives in the four arena buffers (weights, gradients,
/// Adam m, Adam v), in floats from the start of each buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    /// Parameter name.
    pub name: String,
    /// Offset in each of the four buffers.
    pub at: [usize; 4],
    /// Floats of the parameter.
    pub len: usize,
}

/// Contract of the parameter arena: names are unique; each parameter's weight,
/// gradient, m and v sit at the same offset of their buffers and inside them;
/// no two parameters share or overlap a slot (so each parameter has exactly
/// one gradient slot and no gradient slot belongs to two parameters).
pub fn check_slots(slots: &[Slot], arena_len: usize) -> Result<(), String> {
    let mut names = HashSet::with_capacity(slots.len());
    for s in slots {
        if !names.insert(s.name.as_str()) {
            return Err(format!("parameter '{}' is registered twice", s.name));
        }
        if s.at.iter().any(|&a| a != s.at[0]) {
            return Err(format!("parameter '{}': weight, gradient, m and v at different offsets {:?}", s.name, s.at));
        }
        if s.at[0].checked_add(s.len).is_none_or(|end| end > arena_len) {
            return Err(format!("parameter '{}': [{}, +{}) leaves the arena of {arena_len} floats", s.name, s.at[0], s.len));
        }
    }
    let mut order: Vec<&Slot> = slots.iter().filter(|s| s.len > 0).collect();
    order.sort_by_key(|s| s.at[0]);
    for w in order.windows(2) {
        if w[0].at[0] + w[0].len > w[1].at[0] {
            return Err(format!("parameters '{}' and '{}' share arena floats (gradient slot collision)", w[0].name, w[1].name));
        }
    }
    Ok(())
}

/// Slots of `params` measured from the four buffer starts `bases` (device
/// addresses). A pointer below its base or off a float boundary is reported as
/// an offset of `usize::MAX`, which [`check_slots`] refuses.
pub fn slots_of(params: &[&Param], bases: [usize; 4]) -> Vec<Slot> {
    let off = |p: usize, b: usize| if p >= b && (p - b).is_multiple_of(4) { (p - b) / 4 } else { usize::MAX };
    params.iter().map(|p| Slot {
        name: p.name().to_string(),
        at: [
            off(p.weight().ptr() as usize, bases[0]),
            off(p.grad().ptr() as usize, bases[1]),
            off(p.m().ptr() as usize, bases[2]),
            off(p.v().ptr() as usize, bases[3]),
        ],
        len: p.len(),
    }).collect()
}

impl crate::model::BrasaModel {
    /// Check the arena contract ([`check_slots`]) on the parameters as
    /// [`params`](crate::model::BrasaModel::params) lists them, and that they
    /// fill the arena (O(parameters), once per model).
    pub(crate) fn check_arena(&self) {
        let params = self.params();
        let bases = self.arena.buffers().map(|p| p.0 as usize);
        let slots = slots_of(&params, bases);
        iara_contract::contract_full!(check_slots(&slots, self.arena.len).is_ok(), "{}", check_slots(&slots, self.arena.len).unwrap_err());
        let used: usize = params.iter().map(|p| p.len().next_multiple_of(4)).sum();
        iara_contract::contract_full!(used == self.arena.len, "params() lists {used} floats, the arena holds {}", self.arena.len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iara_contract::TestRng;

    /// A packed arena as `ParamArena::relocate` builds it (16-byte padding).
    fn packed(r: &mut TestRng) -> (Vec<Slot>, usize) {
        let mut o = 0;
        let slots: Vec<Slot> = (0..r.range(1, 40)).map(|i| {
            let len = r.range(0, 70);
            let s = Slot { name: format!("p{i}"), at: [o; 4], len };
            o += len.next_multiple_of(4);
            s
        }).collect();
        (slots, o)
    }

    /// Contract: packed arenas pass; every single damage of the kinds seen in
    /// real bugs (a shared or overlapping gradient slot, a slot past the end,
    /// a name registered twice) is caught.
    #[test]
    fn slots_property() {
        let mut r = TestRng::new(11);
        let (mut ok, mut caught) = (0, 0);
        for k in 0..20_000 {
            let (mut s, len) = packed(&mut r);
            assert_eq!(check_slots(&s, len), Ok(()), "case {k}");
            ok += 1;
            let i = r.below(s.len());
            let j = r.below(s.len());
            let nonempty = |s: &Slot| s.len > 0;
            let broke = match r.below(5) {
                // Gradient of i pointed at the gradient slot of j.
                0 if i != j && nonempty(&s[i]) && nonempty(&s[j]) => { s[i].at[1] = s[j].at[1]; true }
                // The parameter's gradient slot shifted into its neighbour.
                1 if nonempty(&s[i]) => { s[i].at[1] += r.range(1, 3); true }
                // Slot past the end of the arena.
                2 if nonempty(&s[i]) => { let l = s[i].len; s[i].at = [len - l + r.range(1, 5); 4]; true }
                // A name registered twice.
                3 if i != j => { s[i].name = s[j].name.clone(); true }
                // Two whole parameters overlapping.
                4 if i != j && nonempty(&s[i]) && nonempty(&s[j]) => { let a = s[j].at[0] + r.below(s[j].len); s[i].at = [a; 4]; true }
                _ => false,
            };
            if broke {
                assert!(check_slots(&s, len).is_err(), "case {k}: damage not caught: {s:?}");
                caught += 1;
            }
        }
        assert!(ok == 20_000 && caught > 10_000, "{ok} {caught}");
    }
}
