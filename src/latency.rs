//! Automatic frame latency (1 <-> 2). In a window tied to display refresh, frame latency 1 gives the shortest input -> display latency, but CPU and GPU work
//! must finish back to back within one refresh period, so heavy scenes miss refreshes (60 Hz frames mixed into 120 Hz). Once misses start, raise to 2;
//! try lowering to 1 when CPU + GPU work stays within the FIT fraction of the period for long enough, or after hold frames (tied to display refresh, the GPU clock drops and measured GPU time
//! inflates, so measurements alone never bring it down). If misses resume soon after lowering, double the next hold (10 s -> max 60 s, to avoid oscillation).
//! Misses right after opening a scene (WARM frames) are not counted (first uploads, shader warm-up).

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
/// Lower to 1 by measurement: CPU + GPU within FIT for this many frames in a row
const FIT_RUN: u32 = 600;

pub(crate) struct AutoLatency { pub cur: u32, last: Option<std::time::Instant>, frame: u32, miss: [u32; MISSES as usize], mi: usize, ok: u32, hold: u32, since: u32, pub switches: u32 }

impl AutoLatency {
    pub fn new(start: u32) -> Self { AutoLatency { cur: start.clamp(1, 2), last: None, frame: 0, miss: [0; MISSES as usize], mi: 0, ok: 0, hold: HOLD0, since: u32::MAX, switches: 0 } }
    /// Call after present. period = display refresh period \[s\], cpu, gpu = this frame's CPU draw work and GPU time \[ms\] (NaN if GPU cannot be measured). Returns: frame latency to switch to
    pub fn after_present(&mut self, period: f32, cpu_ms: f32, gpu_ms: f32) -> Option<u32> {
        let now = std::time::Instant::now();
        let dt = self.last.map(|t| (now - t).as_secs_f32()); self.last = Some(now);
        self.frame = self.frame.wrapping_add(1); self.since = self.since.saturating_add(1);
        let p_ms = period * 1e3;
        if self.cur == 1 {
            if self.frame > WARM && dt.is_some_and(|d| d > period * MISS) {
                self.miss[self.mi] = self.frame; self.mi = (self.mi + 1) % self.miss.len();
                if self.miss.iter().all(|&f| f != 0 && self.frame.wrapping_sub(f) < WIN) {
                    // Missed again soon after lowering to 1: wait longer next time
                    self.hold = if self.since < self.hold { (self.hold * 2).min(HOLD_MAX) } else { HOLD0 };
                    self.miss = [0; MISSES as usize]; self.ok = 0; self.since = 0; self.cur = 2; self.switches += 1;
                    return Some(2);
                }
            }
        } else if gpu_ms.is_finite() {
            if cpu_ms + gpu_ms < p_ms * FIT { self.ok += 1; } else { self.ok = 0; }
        }
        if self.cur == 2 && (self.ok >= FIT_RUN || self.since >= self.hold) { self.ok = 0; self.since = 0; self.cur = 1; self.switches += 1; return Some(1); }
        None
    }
}
