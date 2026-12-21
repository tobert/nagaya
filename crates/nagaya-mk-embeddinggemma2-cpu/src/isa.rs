//! Runtime instruction-set selection: SSE2 (baseline on x86_64), AVX2, or AVX-512F.
//! Every level executes identical IEEE-754 non-FMA operations in the same fixed 8-lane pairwise order (spec 8.5).

use std::cell::Cell;
use std::sync::OnceLock;

/// Instruction-set levels ordered from narrowest to widest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// SSE2 on x86_64; plain arrays elsewhere.
    Sse,
    /// AVX2 (8 `f32` lanes per register).
    Avx2,
    /// AVX-512F (16 `f32` lanes per register).
    Avx512,
}

impl Level {
    pub const ALL: [Level; 3] = [Level::Sse, Level::Avx2, Level::Avx512];

    pub fn name(self) -> &'static str {
        match self {
            Level::Sse => "sse",
            Level::Avx2 => "avx2",
            Level::Avx512 => "avx512",
        }
    }
}

/// Best supported level on the current CPU.
pub fn detected() -> Level {
    static D: OnceLock<Level> = OnceLock::new();
    *D.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2") {
                return Level::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return Level::Avx2;
            }
        }
        Level::Sse
    })
}

thread_local! {
    static CAP: Cell<Level> = const { Cell::new(Level::Avx512) };
}

/// Effective level for the current thread (`detected().min(cap)`).
pub fn level() -> Level {
    detected().min(CAP.with(Cell::get))
}

/// Executes `f` with this thread capped at `cap`. Panics if the CPU lacks `cap`.
pub fn with_level<R>(cap: Level, f: impl FnOnce() -> R) -> R {
    assert!(
        cap <= detected(),
        "the CPU does not have {}; its best level is {}",
        cap.name(),
        detected().name()
    );
    struct Restore(Level);
    impl Drop for Restore {
        fn drop(&mut self) {
            CAP.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(CAP.with(|c| c.replace(cap)));
    f()
}

macro_rules! leveled {
    ($(#[$m:meta])* fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? = $body:ident;) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        fn $name(level: $crate::isa::Level, $($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn avx2($($a: $t),*) $(-> $r)? {
                $body::<$crate::lanes::Avx2>($($a),*)
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx512f")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn avx512($($a: $t),*) $(-> $r)? {
                $body::<$crate::lanes::Avx512>($($a),*)
            }
            match level {
                $crate::isa::Level::Sse => $body::<$crate::lanes::Sse>($($a),*),
                // SAFETY: `isa::level()` is at most `isa::detected()`, so the CPU supports AVX2.
                #[cfg(target_arch = "x86_64")]
                $crate::isa::Level::Avx2 => unsafe { avx2($($a),*) },
                // SAFETY: `isa::level()` is at most `isa::detected()`, so the CPU supports AVX-512F.
                #[cfg(target_arch = "x86_64")]
                $crate::isa::Level::Avx512 => unsafe { avx512($($a),*) },
                #[cfg(not(target_arch = "x86_64"))]
                _ => unreachable!("only SSE is detected on this machine"),
            }
        }
    };
}
pub(crate) use leveled;
