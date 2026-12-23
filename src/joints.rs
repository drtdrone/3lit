//! Ranges of the shared joint matrix buffer: skinned parts take a range and give it back when they are removed.
//! Only touched when parts are added, skinned or removed, never inside a frame.

/// First-fit range allocator. `free` is sorted by offset and never holds two ranges that touch
pub(crate) struct JointPool { cap: u32, free: Vec<(u32, u32)> }

impl JointPool {
    pub fn new(cap: u32) -> Self { JointPool { cap, free: vec![(0, cap)] } }
    pub fn capacity(&self) -> u32 { self.cap }
    pub fn used(&self) -> u32 { self.cap - self.free.iter().map(|f| f.1).sum::<u32>() }
    pub fn clear(&mut self) { self.free.clear(); self.free.push((0, self.cap)); }
    /// Offset of `n` joints in a row, or None if no gap is long enough
    pub fn take(&mut self, n: u32) -> Option<u32> {
        if n == 0 { return None; }
        let i = self.free.iter().position(|f| f.1 >= n)?;
        let off = self.free[i].0;
        if self.free[i].1 == n { self.free.remove(i); } else { self.free[i] = (off + n, self.free[i].1 - n); }
        Some(off)
    }
    /// Give back a range that `take` handed out, joining it with the gaps on either side
    pub fn give(&mut self, (off, n): (u32, u32)) {
        let i = self.free.partition_point(|f| f.0 < off);
        debug_assert!(self.free.get(i).is_none_or(|f| off + n <= f.0) && (i == 0 || self.free[i - 1].0 + self.free[i - 1].1 <= off), "joint range given back twice");
        self.free.insert(i, (off, n));
        if self.free.get(i + 1).is_some_and(|f| f.0 == off + n) { self.free[i].1 += self.free.remove(i + 1).1; }
        if i > 0 && self.free[i - 1].0 + self.free[i - 1].1 == off { let n = self.free.remove(i).1; self.free[i - 1].1 += n; }
    }
}

#[cfg(test)]
mod tests {
    use super::JointPool;

    #[test]
    fn ranges_never_overlap_and_all_come_back() {
        let mut p = JointPool::new(500);
        let mut held: Vec<(u32, u32)> = vec![];
        let mut s = 7u32;
        for step in 0..5000 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = (s >> 16) % 40 + 1;
            if held.is_empty() || (s >> 8) % 5 < 3 {
                if let Some(o) = p.take(n) { assert!(o + n <= 500 && held.iter().all(|h| o + n <= h.0 || h.0 + h.1 <= o), "overlap at step {step}"); held.push((o, n)); }
            } else { let k = s as usize % held.len(); p.give(held.swap_remove(k)); }
            assert_eq!(p.used(), held.iter().map(|h| h.1).sum::<u32>());
        }
        for h in held { p.give(h); }
        assert_eq!(p.take(500), Some(0), "the gaps must join into one again");
        assert_eq!(p.take(1), None);
        p.clear();
        assert_eq!((p.used(), p.take(0)), (0, None));
    }
}
