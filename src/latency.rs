//! Automatic frame latency (1 <-> 2). In a window tied to display refresh, frame latency 1 gives the shortest input -> display latency, but CPU and GPU work
//! must finish back to back within one refresh period, so heavy scenes miss refreshes (60 Hz frames mixed into 120 Hz). Once misses start, raise to 2;
//! try lowering to 1 when CPU + GPU work stays within the FIT fraction of the period for long enough, or after hold frames (tied to display refresh, the GPU clock drops and measured GPU time
//! inflates, so measurements alone never bring it down). If misses resume soon after lowering, double the next hold (10 s -> max 60 s, to avoid oscillation).
//! Misses right after opening a scene (WARM frames) are not counted (first uploads, shader warm-up).
//! A switch rebuilds the window surface. Metal does that within a frame or two, but Vulkan and DX12 first wait for the GPU to run empty, which can
//! freeze the picture for 0.1 s and more, far worse than the one refresh of latency it can win. So the first switch is timed, and where it froze
//! the picture 2 stays until the next scene is opened, where nobody sees the surface being rebuilt.

/// A present interval this late counts as a missed refresh
const MISS: f32 = 1.5;
/// Window \[frames\] for counting missed refreshes; this many misses within it raises to 2
const WIN: u32 = 120;
const MISSES: u32 = 3;
/// To lower to 1: CPU + GPU within this fraction of the period
const FIT: f32 = 0.7;
/// Frames that must fit in a row before lowering to 1 (initial, max)
const HOLD0: u32 = 1200;
const HOLD_MAX: u32 = 7200;
const WARM: u32 = 240;
/// A switch that kept the picture still longer than this many refreshes plus this time \[s\] is too dear to repeat in view
const DEAR: (f32, f32) = (2.0, 0.02);
/// Lower to 1 by measurement: CPU + GPU within FIT for this many frames in a row
const FIT_RUN: u32 = 600;

pub(crate) struct AutoLatency { pub cur: u32, last: Option<std::time::Instant>, frame: u32, miss: [u32; MISSES as usize], mi: usize, ok: u32, hold: u32, since: u32, pub switches: u32,
    /// The next interval holds the rebuilt surface / such an interval was too long
    rebuilt: bool, dear: bool }

impl AutoLatency {
    pub fn new(start: u32) -> Self { AutoLatency { cur: start.clamp(1, 2), last: None, frame: 0, miss: [0; MISSES as usize], mi: 0, ok: 0, hold: HOLD0, since: u32::MAX, switches: 0, rebuilt: false, dear: false } }
    /// A new scene is being opened: true = go back to latency 1 now, while the surface can be rebuilt unseen
    pub fn new_scene(&mut self) -> bool {
        (self.last, self.frame, self.miss, self.ok, self.rebuilt) = (None, 0, [0; MISSES as usize], 0, false);
        let lower = self.dear && self.cur == 2;
        if lower { self.cur = 1; self.switches += 1; }
        lower
    }
    /// Call after present, at time now. period = display refresh period \[s\], cpu, gpu = this frame's CPU draw work and GPU time \[ms\] (NaN if GPU cannot be measured). Returns: frame latency to switch to
    pub fn after_present(&mut self, now: std::time::Instant, period: f32, cpu_ms: f32, gpu_ms: f32) -> Option<u32> {
        let mut dt = self.last.map(|t| (now - t).as_secs_f32()); self.last = Some(now);
        if std::mem::take(&mut self.rebuilt) {
            if let Some(d) = dt.take() { self.dear |= d > DEAR.0 * period + DEAR.1; }
        }
        self.frame = self.frame.wrapping_add(1); self.since = self.since.saturating_add(1);
        let p_ms = period * 1e3;
        if self.cur == 1 {
            if self.frame > WARM && dt.is_some_and(|d| d > period * MISS) {
                self.miss[self.mi] = self.frame; self.mi = (self.mi + 1) % self.miss.len();
                if self.miss.iter().all(|&f| f != 0 && self.frame.wrapping_sub(f) < WIN) {
                    // Missed again soon after lowering to 1: wait longer next time
                    self.hold = if self.since < self.hold { (self.hold * 2).min(HOLD_MAX) } else { HOLD0 };
                    self.miss = [0; MISSES as usize]; self.ok = 0; self.since = 0; self.cur = 2; self.switches += 1; self.rebuilt = true;
                    return Some(2);
                }
            }
        } else if gpu_ms.is_finite() {
            if cpu_ms + gpu_ms < p_ms * FIT { self.ok += 1; } else { self.ok = 0; }
        }
        if self.cur == 2 && !self.dear && (self.ok >= FIT_RUN || self.since >= self.hold) { self.ok = 0; self.since = 0; self.cur = 1; self.switches += 1; self.rebuilt = true; return Some(1); }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Two minutes of a scene too heavy for latency 1 (every tenth refresh missed there, none at 2) on a 144 Hz display, each switch keeping
    /// the picture still for `freeze` ms. Returns the intervals over 50 ms and the state
    fn fly(a: &mut AutoLatency, freeze: f64) -> u32 {
        let p = 1.0 / 144.0;
        let (mut t, mut long, mut extra) = (std::time::Instant::now(), 0, 0.0);
        for k in 0..120 * 144u32 {
            let dt = p + extra + if a.cur == 1 && k % 10 == 0 { p } else { 0.0 };
            long += (dt > 0.05) as u32;
            t += Duration::from_secs_f64(dt);
            // vsync slows the GPU clock down: the measured time never fits
            extra = if a.after_present(t, p as f32, 2.0, 5.0).is_some() { freeze * 1e-3 } else { 0.0 };
        }
        long
    }

    #[test]
    fn a_freezing_switch_is_not_repeated_in_view() {
        let mut a = AutoLatency::new(1);
        let long = fly(&mut a, 125.0);
        eprintln!("switches of 125 ms: {} in two minutes, {long} frames over 50 ms", a.switches);
        assert_eq!((long, a.cur), (1, 2));
        // the next scene starts at 1 again, switched while it is being opened
        assert!(a.new_scene() && a.cur == 1);
        assert_eq!(fly(&mut a, 125.0), 1);
    }

    #[test]
    fn a_cheap_switch_keeps_trying_latency_1() {
        let mut a = AutoLatency::new(1);
        assert_eq!(fly(&mut a, 8.0), 0);
        eprintln!("switches of 8 ms: {} in two minutes", a.switches);
        assert!(a.switches >= 5);
        assert!(!a.new_scene());
    }
}
