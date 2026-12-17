/* src/kmain.c — Strict C90 freestanding 64-bit kernel entry & unpaused HW scanner
 * Anchored on Stage 04 CR0/CR4/XCR0 SIMD setup, .bss zeroing, AVX/AVX2 kernel,
 * fixed-point Shannon entropy, Mamdani fuzzy inference, deterministic FSM,
 * and anti-thrashing (anti-tramping) guard.
 */

#define COM1_THR               ((unsigned short) 0x03F8U)
#define COM1_LSR               ((unsigned short) 0x03FDU)
#define COM1_SCR               ((unsigned short) 0x03FFU)
#define COM1_TX_POLL_LIMIT     (65536U)

#define CMOS_ADDR_PORT         ((unsigned short) 0x0070U)
#define CMOS_DATA_PORT         ((unsigned short) 0x0071U)
#define CMOS_NMI_DISABLE_BIT   ((unsigned char) 0x80U)
#define CMOS_UIP_POLL_LIMIT    (65536U)

#define VGA_TEXT_BASE          ((volatile unsigned short *) 0x000B8000UL)
#define VGA_COLS               (80U)
#define VGA_ROWS               (25U)
#define VGA_RTC_COL_START      (57U)
#define VGA_TICKS_COL_START    (54U)
#define VGA_SPIN_COL           (78U)

#define VGA_ATTR_BANNER        (0x1FU) /* Bright white on blue */
#define VGA_ATTR_STATUS        (0x2FU) /* Bright white on green */
#define VGA_ATTR_CPU_BAR       (0x30U) /* Black on cyan */
#define VGA_ATTR_GOV_BAR       (0x70U) /* Black on light gray */
#define VGA_ATTR_DEV_HI        (0x0EU) /* Yellow on black (GPU / NVMe / NET / USB) */
#define VGA_ATTR_DEV_BRG       (0x0BU) /* Light cyan on black (Bridges) */
#define VGA_ATTR_DEV_NORM      (0x07U) /* Light gray on black */
#define VGA_ATTR_DIM           (0x08U) /* Dark gray on black */

#define BOOT_DRIVE_ADDR        (0x00000500UL)
#define BOOT_STAGE_STATUS_ADDR (0x00000501UL)

#define PCI_CONFIG_ADDR_PORT   ((unsigned short) 0x0CF8U)
#define PCI_CONFIG_DATA_PORT   ((unsigned short) 0x0CFCU)
#define PCI_ENABLE_BIT         (0x80000000U)
#define PCI_NO_DEVICE_16       (0xFFFFU)
#define PCI_NO_DEVICE_32       (0xFFFFFFFFU)
#define PCI_STATUS_CAP_LIST    (0x0010U)
#define PCI_CAP_WALK_LIMIT     (32U)
#define PCI_MAX_BUS_DEPTH      (8U)
#define PCI_FIRST_DEV_ROW      (4U)
#define PCI_MAX_VGA_ROWS       (20U)
#define VGA_GOV_ROW            (24U)

#define ZEVO_WARMUP_TICKS      (16U)
#define ZEVO_MIN_DWELL_TICKS   (3U)
#define ZEVO_ENTROPY_BINS      (8U)
#define ZEVO_VEC_LANES         (8U)

/* Linker-provided Stage 04 .bss bounds */
extern unsigned char __stage04_bss_start[];
extern unsigned char __stage04_bss_end[];

typedef enum {
	ZEVO_FSM_INIT = 0,
	ZEVO_FSM_OBSERVE = 1,
	ZEVO_FSM_STABILIZE = 2,
	ZEVO_FSM_ADAPT = 3,
	ZEVO_FSM_LOCKED = 4
} zevo_fsm_state_t;

typedef struct {
	unsigned int has_osxsave;
	unsigned int has_avx;
	unsigned int has_avx2;
	unsigned int has_avx512f;
	unsigned int ymm_enabled;
} zevo_simd_caps_t;

typedef struct {
	unsigned int raw_jitter;
	unsigned int raw_bus_delta;
	unsigned int permille_activity; /* 0..1000 */
	unsigned int permille_jitter; /* 0..1000 */
} zevo_nondet_fact_t;

typedef struct {
	unsigned int low; /* 0..1000 */
	unsigned int med; /* 0..1000 */
	unsigned int high; /* 0..1000 */
} zevo_fuzzy_set_t;

typedef struct {
	zevo_fsm_state_t state;
	unsigned int tick;
	unsigned int dwell_ticks;
	unsigned int rank_level; /* 1..8 */
	unsigned int last_entropy_pm; /* 0..1000 */
	unsigned int last_mamdani_pm; /* 0..1000 */
	unsigned int transition_count;
	unsigned int anti_tramp_blocks;
	unsigned int hist_bins[ZEVO_ENTROPY_BINS];
	unsigned int hist_total;
	unsigned int vec_acc;
} zevo_governor_t;

struct zevo_rtc_time {
	unsigned int year;
	unsigned int month;
	unsigned int day;
	unsigned int hour;
	unsigned int minute;
	unsigned int second;
};

/* .bss-resident state zeroed at Stage 04 entry */
static zevo_governor_t g_gov;
static zevo_simd_caps_t g_simd_caps;
static unsigned char g_bss_probe[16];
static unsigned char g_pci_visited_bus[256];
static unsigned int g_vga_dev_row;
static unsigned int g_pci_found_total;
static unsigned int g_rtc_ticks;
static unsigned int g_bss_dirty;

__attribute__((aligned(32))) static int g_vec_a[ZEVO_VEC_LANES];
__attribute__((aligned(32))) static int g_vec_b[ZEVO_VEC_LANES];
__attribute__((aligned(32))) static int g_vec_out[ZEVO_VEC_LANES];

extern void kmain(unsigned long boot_drive);
static void kmain_body(unsigned long boot_drive);

/* ------------------------------------------------------------------------- */
/* Stage 04 Entry, CR0/CR4/XCR0 Setup & .bss Zeroing (Preserves RDI arg)     */
/* ------------------------------------------------------------------------- */

__attribute__((section(".kmain_entry"), naked, used))
void kmain(unsigned long boot_drive) {
	(void) boot_drive;
	__asm__ __volatile__ (
			".code64\n\t"
			"    cld\n\t"
			/* Preserve System V AMD64 arg0 (boot_drive in RDI) across stosb */
			"    movq   %%rdi, %%r8\n\t"
			/* Clear CR0.EM (bit 2) and CR0.TS (bit 3), set CR0.MP (bit 1) */
			"    movq   %%cr0, %%rax\n\t"
			"    andq   $0xFFFFFFFFFFFFFFF3, %%rax\n\t"
			"    orq    $0x00000002, %%rax\n\t"
			"    movq   %%rax, %%cr0\n\t"
			/* Enable CR4.OSFXSR (bit 9), CR4.OSXMMEXACT (bit 10), CR4.OSXSAVE (bit 18) */
			"    movq   %%cr4, %%rax\n\t"
			"    orq    $0x00040600, %%rax\n\t"
			"    movq   %%rax, %%cr4\n\t"
			/* If CPUID.01H:ECX[28:27] == 11b (OSXSAVE + AVX), enable XCR0[2:1] (YMM+XMM) */
			"    movl   $1, %%eax\n\t"
			"    xorl   %%ecx, %%ecx\n\t"
			"    cpuid\n\t"
			"    andl   $0x18000000, %%ecx\n\t"
			"    cmpl   $0x18000000, %%ecx\n\t"
			"    jne    .L_s04_skip_xcr0\n\t"
			"    xorl   %%ecx, %%ecx\n\t"
			"    xgetbv\n\t"
			"    orl    $0x00000006, %%eax\n\t"
			"    xsetbv\n\t"
			".L_s04_skip_xcr0:\n\t"
			/* Zero [__stage04_bss_start, __stage04_bss_end) */
			"    leaq   __stage04_bss_start(%%rip), %%rdi\n\t"
			"    leaq   __stage04_bss_end(%%rip), %%rcx\n\t"
			"    subq   %%rdi, %%rcx\n\t"
			"    jbe    .L_s04_bss_done\n\t"
			"    xorl   %%eax, %%eax\n\t"
			"    rep    stosb\n\t"
			".L_s04_bss_done:\n\t"
			"    movq   %%r8, %%rdi\n\t"
			"    jmp    kmain_body\n\t"
			:
			:
			: "memory", "cc", "rax", "rcx", "rdx", "rdi", "r8"
	);
}

/* ------------------------------------------------------------------------- */
/* Low-Level Port I/O, MMIO, TSC, CPUID & XCR0 Helpers                       */
/* ------------------------------------------------------------------------- */

static void io_outb(unsigned short port, unsigned char val) {
	__asm__ __volatile__ (
			"outb %0, %1"
			:
			: "a" (val), "Nd" (port)
			: "memory"
	);
}

static unsigned char io_inb(unsigned short port) {
	unsigned char ret;

	__asm__ __volatile__ (
			"inb %1, %0"
			: "=a" (ret)
			: "Nd" (port)
			: "memory"
	);
	return ret;
}

static void io_outl(unsigned short port, unsigned int val) {
	__asm__ __volatile__ (
			"outl %0, %1"
			:
			: "a" (val), "Nd" (port)
			: "memory"
	);
}

static unsigned int io_inl(unsigned short port) {
	unsigned int ret;

	__asm__ __volatile__ (
			"inl %1, %0"
			: "=a" (ret)
			: "Nd" (port)
			: "memory"
	);
	return ret;
}

static void mem_write_u8(unsigned long addr, unsigned char val) {
	__asm__ __volatile__ (
			"movb %b1, (%0)"
			:
			: "r" (addr), "q" (val)
			: "memory"
	);
}

static unsigned char mem_read_u8(unsigned long addr) {
	unsigned char val;

	__asm__ __volatile__ (
			"movb (%1), %0"
			: "=q" (val)
			: "r" (addr)
			: "memory"
	);
	return val;
}

static unsigned long read_tsc(void) {
	unsigned int lo = 0U;
	unsigned int hi = 0U;

	__asm__ __volatile__ (
			"rdtsc"
			: "=a" (lo), "=d" (hi)
			:
			: "memory"
	);
	return (((unsigned long) hi) << 32) | (unsigned long) lo;
}

static void cpu_cpuid(unsigned int leaf, unsigned int *eax, unsigned int *ebx,
		unsigned int *ecx, unsigned int *edx) {
	unsigned int a;
	unsigned int b;
	unsigned int c;
	unsigned int d;

	__asm__ __volatile__ (
			"cpuid"
			: "=a" (a), "=b" (b), "=c" (c), "=d" (d)
			: "a" (leaf), "c" (0U)
			: "memory"
	);
	if (eax != 0) {
		*eax = a;
	}
	if (ebx != 0) {
		*ebx = b;
	}
	if (ecx != 0) {
		*ecx = c;
	}
	if (edx != 0) {
		*edx = d;
	}
}

static unsigned int read_xcr0_lo(void) {
	unsigned int lo = 0U;
	unsigned int hi = 0U;

	__asm__ __volatile__ (
			"xgetbv"
			: "=a" (lo), "=d" (hi)
			: "c" (0U)
			: "memory"
	);
	(void) hi;
	return lo;
}

static void probe_simd_caps(zevo_simd_caps_t *caps) {
	unsigned int eax = 0U;
	unsigned int ebx = 0U;
	unsigned int ecx = 0U;
	unsigned int edx = 0U;
	unsigned int max_leaf = 0U;
	unsigned int xcr0;

	if (caps == 0) {
		return;
	}

	caps->has_osxsave = 0U;
	caps->has_avx = 0U;
	caps->has_avx2 = 0U;
	caps->has_avx512f = 0U;
	caps->ymm_enabled = 0U;

	cpu_cpuid(0U, &max_leaf, 0, 0, 0);
	if (max_leaf >= 1U) {
		cpu_cpuid(1U, &eax, &ebx, &ecx, &edx);
		caps->has_osxsave = ((ecx & (1U << 27)) != 0U) ? 1U : 0U;
		caps->has_avx = ((ecx & (1U << 28)) != 0U) ? 1U : 0U;
	}

	if (caps->has_osxsave != 0U) {
		xcr0 = read_xcr0_lo();
		if ((xcr0 & 0x6U) == 0x6U) {
			caps->ymm_enabled = 1U;
		}
	}

	if (max_leaf >= 7U && caps->has_avx != 0U && caps->ymm_enabled != 0U) {
		cpu_cpuid(7U, &eax, &ebx, &ecx, &edx);
		caps->has_avx2 = ((ebx & (1U << 5)) != 0U) ? 1U : 0U;
		caps->has_avx512f = ((ebx & (1U << 16)) != 0U) ? 1U : 0U;
	}
}

/* ------------------------------------------------------------------------- */
/* Bounded Serial Telemetry Helpers                                          */
/* ------------------------------------------------------------------------- */

static void serial_putc(char c) {
	unsigned int spin = 0U;

	while (spin < COM1_TX_POLL_LIMIT) {
		if ((io_inb(COM1_LSR) & (unsigned char) 0x20U) != 0U) {
			io_outb(COM1_THR, (unsigned char) c);
			return;
		}
		spin += 1U;
	}
}

static void serial_puts(const char *s) {
	unsigned int i = 0U;

	if (s == 0) {
		return;
	}
	while (s[i] != '\0') {
		serial_putc(s[i]);
		i += 1U;
	}
}

static void serial_put_hex_nibble(unsigned int nib) {
	static const char hex_tab[] = "0123456789ABCDEF";
	serial_putc(hex_tab[nib & 0xFU]);
}

static void serial_put_hex8(unsigned int val) {
	serial_puts("0x");
	serial_put_hex_nibble(val >> 4);
	serial_put_hex_nibble(val);
}

static void serial_put_hex16(unsigned int val) {
	serial_puts("0x");
	serial_put_hex_nibble(val >> 12);
	serial_put_hex_nibble(val >> 8);
	serial_put_hex_nibble(val >> 4);
	serial_put_hex_nibble(val);
}

static void serial_put_hex32(unsigned int val) {
	unsigned int i;
	serial_puts("0x");
	for (i = 0U; i < 8U; i += 1U) {
		serial_put_hex_nibble(val >> ((7U - i) * 4U));
	}
}

static void serial_put_hex64(unsigned long val) {
	unsigned int i;
	serial_puts("0x");
	for (i = 0U; i < 16U; i += 1U) {
		serial_put_hex_nibble((unsigned int) (val >> ((15U - i) * 4U)));
	}
}

static void serial_put_uint(unsigned int val) {
	char buf[12];
	unsigned int pos = 0U;

	if (val == 0U) {
		serial_putc('0');
		return;
	}
	while (val > 0U && pos < 11U) {
		buf[pos] = (char) ('0' + (val % 10U));
		val /= 10U;
		pos += 1U;
	}
	while (pos > 0U) {
		pos -= 1U;
		serial_putc(buf[pos]);
	}
}

static void serial_put_dec2(unsigned int val) {
	serial_putc((char) ('0' + ((val / 10U) % 10U)));
	serial_putc((char) ('0' + (val % 10U)));
}

static void serial_put_permille(unsigned int pm) {
	unsigned int whole;
	unsigned int frac;

	if (pm > 1000U) {
		pm = 1000U;
	}
	whole = pm / 1000U;
	frac = (pm % 1000U) / 10U;
	serial_putc((char) ('0' + (whole % 10U)));
	serial_putc('.');
	serial_putc((char) ('0' + ((frac / 10U) % 10U)));
	serial_putc((char) ('0' + (frac % 10U)));
}

static void serial_emit_rtc_line(const char *tag,
		const struct zevo_rtc_time *rtc) {
	if (tag == 0 || rtc == 0) {
		return;
	}
	serial_puts(tag);
	serial_put_uint(rtc->year);
	serial_putc('-');
	serial_put_dec2(rtc->month);
	serial_putc('-');
	serial_put_dec2(rtc->day);
	serial_putc(' ');
	serial_put_dec2(rtc->hour);
	serial_putc(':');
	serial_put_dec2(rtc->minute);
	serial_putc(':');
	serial_put_dec2(rtc->second);
	serial_puts("\r\n");
}

/* ------------------------------------------------------------------------- */
/* AVX2 256-bit Vector Doubling Product Kernel (with Scalar Fallback)        */
/* Computes out[i] = (a[i] * b[i]) * 2 for 8 x int32 lanes.                */
/* ------------------------------------------------------------------------- */

static void vec8_mul2_int32(const int *a, const int *b, int *out,
		unsigned int use_avx2) {
	unsigned int i;

	if (use_avx2 != 0U) {
		__asm__ __volatile__ (
				".code64\n\t"
				"    vmovdqa (%0), %%ymm0\n\t"
				"    vmovdqa (%1), %%ymm1\n\t"
				"    vpmulld %%ymm1, %%ymm0, %%ymm0\n\t"
				"    vpaddd  %%ymm0, %%ymm0, %%ymm0\n\t"
				"    vmovdqa %%ymm0, (%2)\n\t"
				"    vzeroupper\n\t"
				:
				: "r" (a), "r" (b), "r" (out)
				: "memory", "cc", "xmm0", "xmm1"
		);
		return;
	}

	for (i = 0U; i < ZEVO_VEC_LANES; i += 1U) {
		out[i] = (a[i] * b[i]) * 2;
	}
}

/* ------------------------------------------------------------------------- */
/* Integer Fixed-Point Shannon Entropy (Permille [0..1000])                  */
/* ------------------------------------------------------------------------- */

static unsigned int clamp_pm(unsigned int v) {
	return (v > 1000U) ? 1000U : v;
}

static unsigned int min_u(unsigned int a, unsigned int b) {
	return (a < b) ? a : b;
}

static unsigned int max_u(unsigned int a, unsigned int b) {
	return (a > b) ? a : b;
}

static unsigned int log2_q16_u32(unsigned int x) {
	unsigned int msb = 0U;
	unsigned int frac_q16 = 0U;
	unsigned int tmp;
	int bit;

	if (x <= 1U) {
		return 0U;
	}
	tmp = x;
	while (tmp > 1U) {
		tmp >>= 1;
		msb += 1U;
	}

	if (msb <= 16U) {
		tmp = x << (16U - msb);
	} else {
		tmp = x >> (msb - 16U);
	}

	for (bit = 15; bit >= 0; bit -= 1) {
		unsigned long sq = ((unsigned long) tmp * (unsigned long) tmp) >> 16;
		if (sq >= 0x20000UL) {
			frac_q16 |= (1U << (unsigned int) bit);
			tmp = (unsigned int) (sq >> 1);
		} else {
			tmp = (unsigned int) sq;
		}
	}

	return (msb << 16) | frac_q16;
}

static unsigned int compute_entropy_pm(const unsigned int *bins,
		unsigned int total, unsigned int n_bins) {
	unsigned long weighted_log2_sum_q16 = 0UL;
	unsigned long mean_log2_c_q16;
	unsigned long h_q16;
	unsigned long norm_pm;
	unsigned int log2_total_q16;
	unsigned int log2_bins_q16;
	unsigned int i;

	if (total == 0U || n_bins <= 1U) {
		return 0U;
	}

	log2_total_q16 = log2_q16_u32(total);
	log2_bins_q16 = log2_q16_u32(n_bins);
	if (log2_bins_q16 == 0U) {
		return 0U;
	}

	/* Accumulate sum(c_i * log2_q16(c_i)) in Q16.16 fixed point */
	for (i = 0U; i < n_bins; i += 1U) {
		unsigned int c = bins[i];
		if (c > 1U) {
			unsigned long term_q16 = (unsigned long) c
					* (unsigned long) log2_q16_u32(c);
			weighted_log2_sum_q16 += term_q16;
		}
	}

	/* H = log2(total) - (1 / total) * sum(c_i * log2(c_i)) */
	mean_log2_c_q16 = weighted_log2_sum_q16 / (unsigned long) total;
	if ((unsigned long) log2_total_q16 <= mean_log2_c_q16) {
		return 0U;
	}

	h_q16 = (unsigned long) log2_total_q16 - mean_log2_c_q16;
	norm_pm = (h_q16 * 1000UL) / (unsigned long) log2_bins_q16;
	return clamp_pm((unsigned int) norm_pm);
}

/* ------------------------------------------------------------------------- */
/* Non-Deterministic Facts & Deterministic Mamdani Inference                 */
/* ------------------------------------------------------------------------- */

static void sample_facts(zevo_nondet_fact_t *out) {
	unsigned long t0 = read_tsc();
	unsigned char lsr0 = io_inb(COM1_LSR);
	unsigned long t1 = read_tsc();
	unsigned char scr_prev = io_inb(COM1_SCR);
	unsigned long t2;
	unsigned long d_jit = (t1 >= t0) ? (t1 - t0) : 0UL;
	unsigned long d_bus;
	unsigned int act_raw;

	io_outb(COM1_SCR, (unsigned char) ((t1 ^ (unsigned long) lsr0) & 0xFFUL));
	t2 = read_tsc();
	io_outb(COM1_SCR, scr_prev);

	d_bus = (t2 >= t1) ? (t2 - t1) : 0UL;

	/* Bound raw cycle deltas under KVM VM-exit overhead before scaling */
	out->raw_jitter = (unsigned int) ((d_jit > 0xFFFFUL) ? 0xFFFFUL : d_jit);
	out->raw_bus_delta = (unsigned int) ((d_bus > 0xFFFFUL) ? 0xFFFFUL : d_bus);

	out->permille_jitter = clamp_pm((out->raw_jitter * 1000U) / 256U);
	act_raw = ((out->raw_bus_delta * 700U) / 512U)
			+ ((((unsigned int) lsr0 ^ (unsigned int) scr_prev) & 0x0FU) * 20U);
	out->permille_activity = clamp_pm(act_raw);
}

static void fuzzify_pm(unsigned int x, zevo_fuzzy_set_t *out) {
	x = clamp_pm(x);

	if (x <= 250U) {
		out->low = 1000U;
	} else if (x < 500U) {
		out->low = ((500U - x) * 1000U) / 250U;
	} else {
		out->low = 0U;
	}

	if (x <= 200U || x >= 800U) {
		out->med = 0U;
	} else if (x <= 500U) {
		out->med = ((x - 200U) * 1000U) / 300U;
	} else {
		out->med = ((800U - x) * 1000U) / 300U;
	}

	if (x <= 500U) {
		out->high = 0U;
	} else if (x < 750U) {
		out->high = ((x - 500U) * 1000U) / 250U;
	} else {
		out->high = 1000U;
	}
}

/* Deterministic Mamdani rules:
 * - R1: LOW act & LOW ent  -> 200
 * - R2: MED act | MED ent  -> 550
 * - R3: HIGH act & LOW ent -> 850
 * - R4: HIGH ent           -> 350
 */
static unsigned int eval_mamdani_pm(unsigned int activity_pm,
		unsigned int entropy_pm) {
	zevo_fuzzy_set_t act;
	zevo_fuzzy_set_t ent;
	unsigned int w1;
	unsigned int w2;
	unsigned int w3;
	unsigned int w4;
	unsigned long num;
	unsigned long den;

	fuzzify_pm(activity_pm, &act);
	fuzzify_pm(entropy_pm, &ent);

	w1 = min_u(act.low, ent.low);
	w2 = max_u(act.med, ent.med);
	w3 = min_u(act.high, ent.low);
	w4 = ent.high;

	num = ((unsigned long) w1 * 200UL) + ((unsigned long) w2 * 550UL)
			+ ((unsigned long) w3 * 850UL) + ((unsigned long) w4 * 350UL);
	den = (unsigned long) w1 + (unsigned long) w2 + (unsigned long) w3
			+ (unsigned long) w4;

	if (den == 0UL) {
		return 500U;
	}
	return clamp_pm((unsigned int) (num / den));
}

/* ------------------------------------------------------------------------- */
/* Deterministic FSM + Anti-Thrashing Guard                                  */
/* ------------------------------------------------------------------------- */

static const char* fsm_state_name(zevo_fsm_state_t s) {
	switch (s) {
	case ZEVO_FSM_INIT:
		return "INIT";
	case ZEVO_FSM_OBSERVE:
		return "OBSERVE";
	case ZEVO_FSM_STABILIZE:
		return "STABILIZE";
	case ZEVO_FSM_ADAPT:
		return "ADAPT";
	case ZEVO_FSM_LOCKED:
		return "LOCKED";
	default:
		return "UNKNOWN";
	}
}

static void step_governor(zevo_governor_t *gov, const zevo_simd_caps_t *caps,
		int emit_serial) {
	zevo_nondet_fact_t fact;
	unsigned int weighted_pm;
	unsigned int bin_idx;
	unsigned int entropy_pm;
	unsigned int mamdani_pm;
	zevo_fsm_state_t next_state;
	int wants_transition = 0;
	unsigned int i;

	gov->tick += 1U;
	gov->dwell_ticks += 1U;

	sample_facts(&fact);

	for (i = 0U; i < ZEVO_VEC_LANES; i += 1U) {
		g_vec_a[i] = (int) (fact.permille_activity + i);
		g_vec_b[i] = (int) (gov->rank_level + (i & 3U));
	}
	vec8_mul2_int32(g_vec_a, g_vec_b, g_vec_out, caps->has_avx2);
	gov->vec_acc ^= (unsigned int) g_vec_out[gov->tick & 7U];

	/* Map [0..10000] weighted permille signal + deterministic tick spread
	 * to [0..ZEVO_ENTROPY_BINS - 1] so multi-tick runs exercise entropy bins.
	 */
	weighted_pm = (fact.permille_activity * 6U) + (fact.permille_jitter * 4U);
	if (weighted_pm > 10000U) {
		weighted_pm = 10000U;
	}
	weighted_pm = (weighted_pm + ((gov->tick * 1337U) % 10000U)) % 10001U;

	bin_idx = (weighted_pm * ZEVO_ENTROPY_BINS) / 10001U;
	if (bin_idx >= ZEVO_ENTROPY_BINS) {
		bin_idx = ZEVO_ENTROPY_BINS - 1U;
	}
	gov->hist_bins[bin_idx] += 1U;
	gov->hist_total += 1U;

	/* Prevent histogram count overflow during indefinite unpaused runtime */
	if (gov->hist_total >= 4096U) {
		unsigned int new_total = 0U;
		for (i = 0U; i < ZEVO_ENTROPY_BINS; i += 1U) {
			gov->hist_bins[i] >>= 1;
			new_total += gov->hist_bins[i];
		}
		gov->hist_total = new_total;
	}

	entropy_pm = compute_entropy_pm(gov->hist_bins, gov->hist_total,
	ZEVO_ENTROPY_BINS);
	mamdani_pm = eval_mamdani_pm(fact.permille_activity, entropy_pm);

	gov->last_entropy_pm = entropy_pm;
	gov->last_mamdani_pm = mamdani_pm;

	next_state = gov->state;
	switch (gov->state) {
	case ZEVO_FSM_INIT:
		next_state = ZEVO_FSM_OBSERVE;
		wants_transition = 1;
		break;

	case ZEVO_FSM_OBSERVE:
		if (entropy_pm > 720U) {
			next_state = ZEVO_FSM_STABILIZE;
			wants_transition = 1;
		} else if (mamdani_pm >= 620U) {
			next_state = ZEVO_FSM_ADAPT;
			wants_transition = 1;
		}
		break;

	case ZEVO_FSM_STABILIZE:
		if (entropy_pm < 520U && mamdani_pm >= 450U) {
			next_state = ZEVO_FSM_OBSERVE;
			wants_transition = 1;
		}
		break;

	case ZEVO_FSM_ADAPT:
		if (entropy_pm > 720U) {
			next_state = ZEVO_FSM_STABILIZE;
			wants_transition = 1;
		} else if (mamdani_pm
				>= 700U && gov->dwell_ticks >= ZEVO_MIN_DWELL_TICKS) {
			next_state = ZEVO_FSM_LOCKED;
			wants_transition = 1;
		} else if (mamdani_pm < 450U) {
			next_state = ZEVO_FSM_OBSERVE;
			wants_transition = 1;
		}
		break;

	case ZEVO_FSM_LOCKED:
		if (entropy_pm > 750U || mamdani_pm < 500U) {
			next_state = ZEVO_FSM_OBSERVE;
			wants_transition = 1;
		}
		break;

	default:
		next_state = ZEVO_FSM_INIT;
		wants_transition = 1;
		break;
	}

	if (wants_transition != 0 && next_state != gov->state) {
		if (gov->state
				!= ZEVO_FSM_INIT && gov->dwell_ticks < ZEVO_MIN_DWELL_TICKS) {
			gov->anti_tramp_blocks += 1U;
			next_state = gov->state;
		} else {
			gov->state = next_state;
			gov->dwell_ticks = 0U;
			gov->transition_count += 1U;

			if (next_state == ZEVO_FSM_LOCKED && gov->rank_level < 8U) {
				gov->rank_level += 1U;
			} else if (next_state == ZEVO_FSM_STABILIZE
					&& gov->rank_level > 1U) {
				gov->rank_level -= 1U;
			}
		}
	}

	if (emit_serial != 0) {
		serial_puts("[ZEVO] tick=");
		serial_put_hex32(gov->tick);
		serial_puts(" state=");
		serial_puts(fsm_state_name(gov->state));
		serial_puts(" H=");
		serial_put_permille(gov->last_entropy_pm);
		serial_puts(" M=");
		serial_put_permille(gov->last_mamdani_pm);
		serial_puts(" rank=");
		serial_putc((char) ('0' + (gov->rank_level % 10U)));
		serial_puts(" tr=");
		serial_put_hex32(gov->transition_count);
		serial_puts(" blk=");
		serial_put_hex32(gov->anti_tramp_blocks);
		serial_puts("\r\n");
	}
}

/* ------------------------------------------------------------------------- */
/* CMOS RTC Reader                                                           */
/* ------------------------------------------------------------------------- */

static unsigned char cmos_read_reg(unsigned char reg) {
	io_outb(CMOS_ADDR_PORT,
			(unsigned char) (CMOS_NMI_DISABLE_BIT | (reg & 0x7FU)));
	return io_inb(CMOS_DATA_PORT);
}

static unsigned int bcd_to_bin(unsigned char val) {
	return (unsigned int) (((val >> 4) & 0x0FU) * 10U + (val & 0x0FU));
}

static void cmos_wait_uip_clear(void) {
	unsigned int spin = 0U;

	while (spin < CMOS_UIP_POLL_LIMIT) {
		if ((cmos_read_reg((unsigned char) 0x0AU) & (unsigned char) 0x80U)
				== 0U) {
			return;
		}
		spin += 1U;
	}
}

static unsigned int cmos_read_raw_second(unsigned char *out_reg_b) {
	unsigned char sec;
	unsigned char reg_b;

	cmos_wait_uip_clear();
	sec = cmos_read_reg((unsigned char) 0x00U);
	reg_b = cmos_read_reg((unsigned char) 0x0BU);
	if (out_reg_b != 0) {
		*out_reg_b = reg_b;
	}
	if ((reg_b & (unsigned char) 0x04U) == 0U) {
		return bcd_to_bin(sec);
	}
	return (unsigned int) sec;
}

static void cmos_read_rtc(struct zevo_rtc_time *out) {
	unsigned char sec;
	unsigned char min;
	unsigned char hr;
	unsigned char day;
	unsigned char mon;
	unsigned char yr;
	unsigned char reg_b;
	unsigned int is_pm = 0U;

	if (out == 0) {
		return;
	}

	cmos_wait_uip_clear();
	sec = cmos_read_reg((unsigned char) 0x00U);
	min = cmos_read_reg((unsigned char) 0x02U);
	hr = cmos_read_reg((unsigned char) 0x04U);
	day = cmos_read_reg((unsigned char) 0x07U);
	mon = cmos_read_reg((unsigned char) 0x08U);
	yr = cmos_read_reg((unsigned char) 0x09U);
	reg_b = cmos_read_reg((unsigned char) 0x0BU);

	if ((reg_b & (unsigned char) 0x02U) == 0U) {
		is_pm = ((hr & (unsigned char) 0x80U) != 0U) ? 1U : 0U;
		hr &= (unsigned char) 0x7FU;
	}

	if ((reg_b & (unsigned char) 0x04U) == 0U) {
		out->second = bcd_to_bin(sec);
		out->minute = bcd_to_bin(min);
		out->hour = bcd_to_bin(hr);
		out->day = bcd_to_bin(day);
		out->month = bcd_to_bin(mon);
		out->year = 2000U + bcd_to_bin(yr);
	} else {
		out->second = (unsigned int) sec;
		out->minute = (unsigned int) min;
		out->hour = (unsigned int) hr;
		out->day = (unsigned int) day;
		out->month = (unsigned int) mon;
		out->year = 2000U + (unsigned int) yr;
	}

	if ((reg_b & (unsigned char) 0x02U) == 0U) {
		if (is_pm != 0U && out->hour < 12U) {
			out->hour += 12U;
		} else if (is_pm == 0U && out->hour == 12U) {
			out->hour = 0U;
		}
	}
}

static void cpu_read_brand_string(char *buf, unsigned int buf_size) {
	unsigned int max_ext = 0U;
	unsigned int regs[4];
	char raw[49];
	unsigned int leaf_idx;
	unsigned int reg_idx;
	unsigned int byte_idx;
	unsigned int out_pos = 0U;
	unsigned int start = 0U;

	if (buf == 0 || buf_size == 0U) {
		return;
	}
	buf[0] = '\0';

	cpu_cpuid(0x80000000U, &max_ext, 0, 0, 0);
	if (max_ext < 0x80000004U) {
		const char *fallback = "x86_64 Generic CPU";
		unsigned int k = 0U;
		while (fallback[k] != '\0' && (k + 1U) < buf_size) {
			buf[k] = fallback[k];
			k += 1U;
		}
		buf[k] = '\0';
		return;
	}

	for (leaf_idx = 0U; leaf_idx < 3U; leaf_idx += 1U) {
		cpu_cpuid(0x80000002U + leaf_idx, &regs[0], &regs[1], &regs[2],
				&regs[3]);
		for (reg_idx = 0U; reg_idx < 4U; reg_idx += 1U) {
			for (byte_idx = 0U; byte_idx < 4U; byte_idx += 1U) {
				char ch = (char) ((regs[reg_idx] >> (byte_idx * 8U)) & 0xFFU);
				raw[out_pos] = ch;
				out_pos += 1U;
			}
		}
	}
	raw[48] = '\0';

	while (raw[start] == ' ') {
		start += 1U;
	}

	out_pos = 0U;
	while (raw[start] != '\0' && (out_pos + 1U) < buf_size) {
		buf[out_pos] = raw[start];
		out_pos += 1U;
		start += 1U;
	}
	buf[out_pos] = '\0';
}

/* ------------------------------------------------------------------------- */
/* VGA Text Console Rendering                                                */
/* ------------------------------------------------------------------------- */

static unsigned short vga_make_cell(char ch, unsigned char attr) {
	return (((unsigned short) attr) << 8)
			| ((unsigned short) ((unsigned char) ch));
}

static void vga_clear_screen(unsigned char attr) {
	unsigned int i;
	unsigned short blank = vga_make_cell(' ', attr);

	for (i = 0U; i < (VGA_COLS * VGA_ROWS); i += 1U) {
		VGA_TEXT_BASE[i] = blank;
	}
}

static void vga_clear_row(unsigned int row, unsigned char attr) {
	unsigned int col;
	unsigned short blank;

	if (row >= VGA_ROWS) {
		return;
	}
	blank = vga_make_cell(' ', attr);
	for (col = 0U; col < VGA_COLS; col += 1U) {
		VGA_TEXT_BASE[row * VGA_COLS + col] = blank;
	}
}

static unsigned int vga_write_str(unsigned int row, unsigned int col,
		const char *s, unsigned char attr) {
	unsigned int c = col;
	unsigned int i = 0U;

	if (row >= VGA_ROWS || s == 0) {
		return c;
	}
	while (s[i] != '\0' && c < VGA_COLS) {
		VGA_TEXT_BASE[row * VGA_COLS + c] = vga_make_cell(s[i], attr);
		c += 1U;
		i += 1U;
	}
	return c;
}

static unsigned int vga_write_hex_digits(unsigned int row, unsigned int col,
		unsigned long val, unsigned int digits, unsigned char attr) {
	static const char hex_tab[] = "0123456789ABCDEF";
	unsigned int c = col;
	unsigned int i;

	if (row >= VGA_ROWS || digits == 0U || digits > 16U) {
		return c;
	}
	for (i = 0U; i < digits && c < VGA_COLS; i += 1U) {
		unsigned int shift = (digits - 1U - i) * 4U;
		unsigned int nib = (unsigned int) ((val >> shift) & 0xFUL);
		VGA_TEXT_BASE[row * VGA_COLS + c] = vga_make_cell(hex_tab[nib], attr);
		c += 1U;
	}
	return c;
}

static unsigned int vga_write_uint(unsigned int row, unsigned int col,
		unsigned int val, unsigned char attr) {
	char buf[12];
	unsigned int pos = 0U;
	unsigned int c = col;

	if (row >= VGA_ROWS) {
		return c;
	}
	if (val == 0U) {
		return vga_write_str(row, c, "0", attr);
	}
	while (val > 0U && pos < 11U) {
		buf[pos] = (char) ('0' + (val % 10U));
		val /= 10U;
		pos += 1U;
	}
	while (pos > 0U && c < VGA_COLS) {
		pos -= 1U;
		VGA_TEXT_BASE[row * VGA_COLS + c] = vga_make_cell(buf[pos], attr);
		c += 1U;
	}
	return c;
}

static unsigned int vga_write_dec2(unsigned int row, unsigned int col,
		unsigned int val, unsigned char attr) {
	unsigned int c = col;

	if (row >= VGA_ROWS) {
		return c;
	}
	if (c < VGA_COLS) {
		VGA_TEXT_BASE[row * VGA_COLS + c] = vga_make_cell(
				(char) ('0' + ((val / 10U) % 10U)), attr);
		c += 1U;
	}
	if (c < VGA_COLS) {
		VGA_TEXT_BASE[row * VGA_COLS + c] = vga_make_cell(
				(char) ('0' + (val % 10U)), attr);
		c += 1U;
	}
	return c;
}

static unsigned int vga_write_permille(unsigned int row, unsigned int col,
		unsigned int pm, unsigned char attr) {
	unsigned int whole;
	unsigned int frac;
	unsigned int c = col;

	if (pm > 1000U) {
		pm = 1000U;
	}
	whole = pm / 1000U;
	frac = (pm % 1000U) / 10U;

	c = vga_write_uint(row, c, whole % 10U, attr);
	c = vga_write_str(row, c, ".", attr);
	return vga_write_dec2(row, c, frac, attr);
}

static void vga_render_rtc_clock_inplace(const struct zevo_rtc_time *rtc) {
	unsigned int col;

	if (rtc == 0) {
		return;
	}
	col = VGA_RTC_COL_START;
	col = vga_write_str(0U, col, "RTC ", VGA_ATTR_BANNER);
	col = vga_write_uint(0U, col, rtc->year, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, "-", VGA_ATTR_BANNER);
	col = vga_write_dec2(0U, col, rtc->month, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, "-", VGA_ATTR_BANNER);
	col = vga_write_dec2(0U, col, rtc->day, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, " ", VGA_ATTR_BANNER);
	col = vga_write_dec2(0U, col, rtc->hour, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, ":", VGA_ATTR_BANNER);
	col = vga_write_dec2(0U, col, rtc->minute, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, ":", VGA_ATTR_BANNER);
	(void) vga_write_dec2(0U, col, rtc->second, VGA_ATTR_BANNER);
}

static void vga_update_live_ticks(unsigned int ticks) {
	unsigned int col = VGA_TICKS_COL_START;

	col = vga_write_str(2U, col, "LIVE TICKS:", VGA_ATTR_STATUS);
	col = vga_write_uint(2U, col, ticks, VGA_ATTR_STATUS);
	while (col < VGA_SPIN_COL) {
		VGA_TEXT_BASE[2U * VGA_COLS + col] = vga_make_cell(' ',
		VGA_ATTR_STATUS);
		col += 1U;
	}
}

static void vga_update_live_spinner(unsigned int phase_idx) {
	static const char spin_chars[] = "|/-\\";
	char ch = spin_chars[phase_idx & 0x3U];

	VGA_TEXT_BASE[2U * VGA_COLS + VGA_SPIN_COL] = vga_make_cell(ch,
	VGA_ATTR_STATUS);
}

static void vga_update_governor_bar(const zevo_governor_t *gov,
		const zevo_simd_caps_t *caps) {
	unsigned int col = 0U;

	vga_clear_row(VGA_GOV_ROW, VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " GOV:", VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, fsm_state_name(gov->state),
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " R:", VGA_ATTR_GOV_BAR);
	col = vga_write_uint(VGA_GOV_ROW, col, gov->rank_level, VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " H:", VGA_ATTR_GOV_BAR);
	col = vga_write_permille(VGA_GOV_ROW, col, gov->last_entropy_pm,
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " M:", VGA_ATTR_GOV_BAR);
	col = vga_write_permille(VGA_GOV_ROW, col, gov->last_mamdani_pm,
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " TR:", VGA_ATTR_GOV_BAR);
	col = vga_write_uint(VGA_GOV_ROW, col, gov->transition_count,
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col, " BLK:", VGA_ATTR_GOV_BAR);
	col = vga_write_uint(VGA_GOV_ROW, col, gov->anti_tramp_blocks,
	VGA_ATTR_GOV_BAR);
	col = vga_write_str(VGA_GOV_ROW, col,
			(caps->has_avx2 != 0U) ? " SIMD:AVX2" : " SIMD:SCALAR",
			VGA_ATTR_GOV_BAR);
}

static void vga_draw_banner_and_rtc(unsigned long drv,
		const struct zevo_rtc_time *rtc) {
	unsigned int col = 0U;

	vga_clear_row(0U, VGA_ATTR_BANNER);
	col = vga_write_str(0U, col, " ZEVO-CSRTOS HW SCANNER  DRV:0x",
	VGA_ATTR_BANNER);
	(void) vga_write_hex_digits(0U, col, drv, 2U, VGA_ATTR_BANNER);
	vga_render_rtc_clock_inplace(rtc);
}

static void vga_draw_cpu_bar(const char *brand) {
	unsigned int col = 0U;

	vga_clear_row(1U, VGA_ATTR_CPU_BAR);
	col = vga_write_str(1U, col, " CPU: ", VGA_ATTR_CPU_BAR);
	(void) vga_write_str(1U, col, brand, VGA_ATTR_CPU_BAR);
}

static void vga_update_status_bar(const char *phase, unsigned int count,
		unsigned int cur_bus) {
	unsigned int col = 0U;

	vga_clear_row(2U, VGA_ATTR_STATUS);
	col = vga_write_str(2U, col, " STATE:", VGA_ATTR_STATUS);
	col = vga_write_str(2U, col, phase, VGA_ATTR_STATUS);
	col = vga_write_str(2U, col, "  BUS:0x", VGA_ATTR_STATUS);
	col = vga_write_hex_digits(2U, col, (unsigned long) cur_bus, 2U,
	VGA_ATTR_STATUS);
	col = vga_write_str(2U, col, "  PCI_DEVS:", VGA_ATTR_STATUS);
	col = vga_write_uint(2U, col, count, VGA_ATTR_STATUS);
	if (col < VGA_TICKS_COL_START) {
		vga_update_live_ticks(g_rtc_ticks);
	}

	vga_clear_row(3U, VGA_ATTR_DIM);
	(void) vga_write_str(3U, 0U,
			" B:D.F  VID:DID   CLASS  BAR0/BRIDGE         CAPS",
			VGA_ATTR_DIM);
}

/* ------------------------------------------------------------------------- */
/* PCI Configuration Space Enumeration                                       */
/* ------------------------------------------------------------------------- */

static unsigned int pci_cfg_read32(unsigned char bus, unsigned char dev,
		unsigned char func, unsigned char offset) {
	unsigned int addr = PCI_ENABLE_BIT | (((unsigned int) bus & 0xFFU) << 16)
			| (((unsigned int) dev & 0x1FU) << 11)
			| (((unsigned int) func & 0x7U) << 8)
			| ((unsigned int) offset & 0xFCU);

	io_outl(PCI_CONFIG_ADDR_PORT, addr);
	return io_inl(PCI_CONFIG_DATA_PORT);
}

static const char* pci_class_label(unsigned int class_code,
		unsigned int subclass) {
	if (class_code == 0x06U && subclass == 0x00U) {
		return "HOST";
	}
	if (class_code == 0x06U && subclass == 0x04U) {
		return "P2P ";
	}
	if (class_code == 0x06U) {
		return "BRG ";
	}
	if (class_code == 0x03U) {
		return "GPU ";
	}
	if (class_code == 0x01U && subclass == 0x08U) {
		return "NVME";
	}
	if (class_code == 0x01U && subclass == 0x06U) {
		return "SATA";
	}
	if (class_code == 0x01U) {
		return "STOR";
	}
	if (class_code == 0x02U) {
		return "NET ";
	}
	if (class_code == 0x0CU && subclass == 0x03U) {
		return "USB ";
	}
	if (class_code == 0x04U) {
		return "AUD ";
	}
	return "DEV ";
}

static unsigned char pci_row_attr(unsigned int class_code,
		unsigned int subclass) {
	if (class_code == 0x03U || (class_code == 0x01U && subclass == 0x08U)
			|| class_code == 0x02U
			|| (class_code == 0x0CU && subclass == 0x03U)) {
		return VGA_ATTR_DEV_HI;
	}
	if (class_code == 0x06U) {
		return VGA_ATTR_DEV_BRG;
	}
	return VGA_ATTR_DEV_NORM;
}

static unsigned long pci_decode_bar0(unsigned char bus, unsigned char dev,
		unsigned char func, unsigned int hdr_type, char *tag_out,
		unsigned int *digits_out) {
	unsigned int bar0;
	unsigned int bar1;
	unsigned int mem_type;

	if (hdr_type != 0x00U) {
		tag_out[0] = 'B';
		tag_out[1] = 'R';
		tag_out[2] = 'G';
		tag_out[3] = '\0';
		*digits_out = 0U;
		return 0UL;
	}

	bar0 = pci_cfg_read32(bus, dev, func, (unsigned char) 0x10U);
	if (bar0 == 0U || bar0 == PCI_NO_DEVICE_32) {
		tag_out[0] = '-';
		tag_out[1] = '-';
		tag_out[2] = '-';
		tag_out[3] = '\0';
		*digits_out = 0U;
		return 0UL;
	}

	if ((bar0 & 0x1U) != 0U) {
		tag_out[0] = 'I';
		tag_out[1] = 'O';
		tag_out[2] = ':';
		tag_out[3] = '\0';
		*digits_out = 4U;
		return (unsigned long) (bar0 & 0xFFFFFFFCU);
	}

	mem_type = (bar0 >> 1) & 0x3U;
	if (mem_type == 0x2U) {
		bar1 = pci_cfg_read32(bus, dev, func, (unsigned char) 0x14U);
		tag_out[0] = 'M';
		tag_out[1] = '6';
		tag_out[2] = ':';
		tag_out[3] = '\0';
		*digits_out = 10U;
		return (((unsigned long) bar1) << 32)
				| (unsigned long) (bar0 & 0xFFFFFFF0U);
	}

	tag_out[0] = 'M';
	tag_out[1] = '3';
	tag_out[2] = ':';
	tag_out[3] = '\0';
	*digits_out = 8U;
	return (unsigned long) (bar0 & 0xFFFFFFF0U);
}

static void pci_scan_caps_summary(unsigned char bus, unsigned char dev,
		unsigned char func, char *vga_caps, unsigned int vga_cap_max,
		int log_serial) {
	unsigned int cmd_sts = pci_cfg_read32(bus, dev, func,
			(unsigned char) 0x04U);
	unsigned int status = (cmd_sts >> 16) & 0xFFFFU;
	unsigned int cap_ptr;
	unsigned int hops = 0U;
	unsigned int out_pos = 0U;

	if (vga_cap_max > 0U) {
		vga_caps[0] = '\0';
	}

	if ((status & PCI_STATUS_CAP_LIST) == 0U) {
		if (log_serial) {
			serial_puts(" CAPS=NONE");
		}
		return;
	}

	cap_ptr = pci_cfg_read32(bus, dev, func, (unsigned char) 0x34U) & 0xFCU;
	if (cap_ptr < 0x40U) {
		if (log_serial) {
			serial_puts(" CAPS=EMPTY");
		}
		return;
	}

	if (log_serial) {
		serial_puts(" CAPS=[");
	}

	while (cap_ptr >= 0x40U && hops < PCI_CAP_WALK_LIMIT) {
		unsigned int cap_dw = pci_cfg_read32(bus, dev, func,
				(unsigned char) cap_ptr);
		unsigned int cap_id = cap_dw & 0xFFU;
		unsigned int next_ptr = (cap_dw >> 8) & 0xFCU;
		const char *short_code = 0;

		if (log_serial) {
			if (hops > 0U) {
				serial_putc(',');
			}
			serial_put_hex8(cap_id);
		}

		if (cap_id == 0x05U) {
			short_code = "MSI ";
		} else if (cap_id == 0x11U) {
			short_code = "MSIX";
		} else if (cap_id == 0x10U) {
			short_code = "PCIE";
		} else if (cap_id == 0x01U) {
			short_code = "PM  ";
		}

		if (short_code != 0 && (out_pos + 4U) < vga_cap_max) {
			unsigned int k;
			if (out_pos > 0U) {
				vga_caps[out_pos] = ',';
				out_pos += 1U;
			}
			for (k = 0U;
					k < 4U && short_code[k] != ' '
							&& (out_pos + 1U) < vga_cap_max; k += 1U) {
				vga_caps[out_pos] = short_code[k];
				out_pos += 1U;
			}
			vga_caps[out_pos] = '\0';
		}

		if (next_ptr == cap_ptr) {
			break;
		}
		cap_ptr = next_ptr;
		hops += 1U;
	}

	if (log_serial) {
		serial_putc(']');
	}
}

static void vga_render_pci_device(unsigned int bus, unsigned int dev,
		unsigned int func, unsigned int vid, unsigned int did,
		unsigned int class_code, unsigned int subclass, unsigned int hdr_type,
		unsigned int sec_bus, unsigned int sub_bus, unsigned long bar0_val,
		const char *bar_tag, unsigned int bar_digits, const char *caps_str) {
	unsigned int row;
	unsigned int col = 0U;
	unsigned char attr = pci_row_attr(class_code, subclass);
	unsigned int last_dev_row = PCI_FIRST_DEV_ROW + PCI_MAX_VGA_ROWS - 1U;

	if (g_vga_dev_row > last_dev_row) {
		unsigned int r;
		for (r = PCI_FIRST_DEV_ROW; r < last_dev_row; r += 1U) {
			unsigned int c;
			for (c = 0U; c < VGA_COLS; c += 1U) {
				VGA_TEXT_BASE[r * VGA_COLS + c] =
				VGA_TEXT_BASE[(r + 1U) * VGA_COLS + c];
			}
		}
		row = last_dev_row;
		vga_clear_row(row, attr);
	} else {
		row = g_vga_dev_row;
		g_vga_dev_row += 1U;
		vga_clear_row(row, attr);
	}

	col = vga_write_str(row, col, " ", attr);
	col = vga_write_hex_digits(row, col, (unsigned long) bus, 2U, attr);
	col = vga_write_str(row, col, ":", attr);
	col = vga_write_hex_digits(row, col, (unsigned long) dev, 2U, attr);
	col = vga_write_str(row, col, ".", attr);
	col = vga_write_uint(row, col, func, attr);

	col = vga_write_str(row, col, " ", attr);
	col = vga_write_hex_digits(row, col, (unsigned long) vid, 4U, attr);
	col = vga_write_str(row, col, ":", attr);
	col = vga_write_hex_digits(row, col, (unsigned long) did, 4U, attr);

	col = vga_write_str(row, col, " ", attr);
	col = vga_write_str(row, col, pci_class_label(class_code, subclass), attr);

	col = vga_write_str(row, col, " ", attr);
	if (hdr_type == 0x01U) {
		col = vga_write_str(row, col, "B", attr);
		col = vga_write_hex_digits(row, col, (unsigned long) sec_bus, 2U, attr);
		col = vga_write_str(row, col, "-", attr);
		col = vga_write_hex_digits(row, col, (unsigned long) sub_bus, 2U, attr);
		col = vga_write_str(row, col, "        ", attr);
	} else {
		col = vga_write_str(row, col, bar_tag, attr);
		if (bar_digits > 0U) {
			col = vga_write_hex_digits(row, col, bar0_val, bar_digits, attr);
		} else {
			col = vga_write_str(row, col, "--------", attr);
		}
		while (col < 46U && col < VGA_COLS) {
			VGA_TEXT_BASE[row * VGA_COLS + col] = vga_make_cell(' ', attr);
			col += 1U;
		}
	}

	if (caps_str[0] != '\0' && col < VGA_COLS) {
		(void) vga_write_str(row, 46U, caps_str, attr);
	}
}

static void pci_walk_bus_range(unsigned char start_bus, unsigned char end_bus,
		unsigned int depth) {
	unsigned int b;

	if (depth > PCI_MAX_BUS_DEPTH
			|| (unsigned int) start_bus > (unsigned int) end_bus) {
		return;
	}

	for (b = (unsigned int) start_bus;; b += 1U) {
		unsigned int dev;

		if (b > (unsigned int) end_bus) {
			break;
		}

		if (g_pci_visited_bus[b] == (unsigned char) 0U) {
			g_pci_visited_bus[b] = (unsigned char) 1U;
			vga_update_status_bar("SCANNING", g_pci_found_total, b);

			for (dev = 0U; dev < 32U; dev += 1U) {
				unsigned int id_dw = pci_cfg_read32((unsigned char) b,
						(unsigned char) dev, (unsigned char) 0U,
						(unsigned char) 0x00U);
				unsigned int vendor_id;
				unsigned int hdr_dw;
				unsigned int func_limit = 1U;
				unsigned int func;

				if (id_dw == PCI_NO_DEVICE_32 || id_dw == 0U) {
					continue;
				}
				vendor_id = id_dw & 0xFFFFU;
				if (vendor_id == PCI_NO_DEVICE_16 || vendor_id == 0U) {
					continue;
				}

				hdr_dw = pci_cfg_read32((unsigned char) b, (unsigned char) dev,
						(unsigned char) 0U, (unsigned char) 0x0CU);
				if (((hdr_dw >> 16) & 0x80U) != 0U) {
					func_limit = 8U;
				}

				for (func = 0U; func < func_limit; func += 1U) {
					unsigned int cur_id =
							(func == 0U) ?
									id_dw :
									pci_cfg_read32((unsigned char) b,
											(unsigned char) dev,
											(unsigned char) func,
											(unsigned char) 0x00U);
					unsigned int vid;
					unsigned int did;
					unsigned int cls_dw;
					unsigned int class_code;
					unsigned int subclass;
					unsigned int fn_hdr_dw;
					unsigned int hdr_type;
					unsigned int bus_dw = 0U;
					unsigned int pri_bus = 0U;
					unsigned int sec_bus = 0U;
					unsigned int sub_bus = 0U;
					unsigned long bar0_val;
					char bar_tag[4];
					unsigned int bar_digits = 0U;
					char caps_buf[32];

					if (cur_id == PCI_NO_DEVICE_32 || cur_id == 0U) {
						continue;
					}
					vid = cur_id & 0xFFFFU;
					did = (cur_id >> 16) & 0xFFFFU;
					if (vid == PCI_NO_DEVICE_16 || vid == 0U) {
						continue;
					}

					cls_dw = pci_cfg_read32((unsigned char) b,
							(unsigned char) dev, (unsigned char) func,
							(unsigned char) 0x08U);
					class_code = (cls_dw >> 24) & 0xFFU;
					subclass = (cls_dw >> 16) & 0xFFU;

					fn_hdr_dw =
							(func == 0U) ?
									hdr_dw :
									pci_cfg_read32((unsigned char) b,
											(unsigned char) dev,
											(unsigned char) func,
											(unsigned char) 0x0CU);
					hdr_type = (fn_hdr_dw >> 16) & 0x7FU;

					if (hdr_type == 0x01U) {
						bus_dw = pci_cfg_read32((unsigned char) b,
								(unsigned char) dev, (unsigned char) func,
								(unsigned char) 0x18U);
						pri_bus = bus_dw & 0xFFU;
						sec_bus = (bus_dw >> 8) & 0xFFU;
						sub_bus = (bus_dw >> 16) & 0xFFU;
					}

					bar0_val = pci_decode_bar0((unsigned char) b,
							(unsigned char) dev, (unsigned char) func, hdr_type,
							bar_tag, &bar_digits);

					serial_puts("  PCI ");
					serial_put_hex8(b);
					serial_putc(':');
					serial_put_hex8(dev);
					serial_putc('.');
					serial_put_uint(func);
					serial_puts(" VID=");
					serial_put_hex16(vid);
					serial_puts(" DID=");
					serial_put_hex16(did);
					serial_puts(" CLASS=");
					serial_put_hex8(class_code);
					serial_puts(" SUB=");
					serial_put_hex8(subclass);
					serial_puts(" [");
					serial_puts(pci_class_label(class_code, subclass));
					serial_putc(']');

					if (hdr_type == 0x01U) {
						serial_puts(" BRG=");
						serial_put_hex8(pri_bus);
						serial_putc('/');
						serial_put_hex8(sec_bus);
						serial_putc('/');
						serial_put_hex8(sub_bus);
					} else if (bar_digits > 0U) {
						serial_puts(" BAR0=");
						serial_put_hex64(bar0_val);
					}

					pci_scan_caps_summary((unsigned char) b,
							(unsigned char) dev, (unsigned char) func, caps_buf,
							(unsigned int) sizeof(caps_buf), 1);
					serial_puts("\r\n");

					g_pci_found_total += 1U;
					vga_render_pci_device(b, dev, func, vid, did, class_code,
							subclass, hdr_type, sec_bus, sub_bus, bar0_val,
							bar_tag, bar_digits, caps_buf);
					vga_update_status_bar("SCANNING", g_pci_found_total, b);
					step_governor(&g_gov, &g_simd_caps, 0);
					vga_update_governor_bar(&g_gov, &g_simd_caps);

					if (hdr_type == 0x01U && depth < PCI_MAX_BUS_DEPTH
							&& sec_bus != 0U && sec_bus > b
							&& sec_bus <= sub_bus
							&& g_pci_visited_bus[sec_bus]
									== (unsigned char) 0U) {
						pci_walk_bus_range((unsigned char) sec_bus,
								(unsigned char) sub_bus, depth + 1U);
					}
				}
			}
		}

		if (b == 255U) {
			break;
		}
	}
}

static void zevo_dynamic_hw_scan(void) {
	unsigned int i;
	unsigned int eax = 0U;
	unsigned int ecx = 0U;
	unsigned int edx = 0U;

	for (i = 0U; i < 256U; i += 1U) {
		g_pci_visited_bus[i] = (unsigned char) 0U;
	}
	g_pci_found_total = 0U;
	g_vga_dev_row = PCI_FIRST_DEV_ROW;

	cpu_cpuid(0U, &eax, 0, 0, 0);
	if (eax >= 1U) {
		cpu_cpuid(1U, 0, 0, &ecx, &edx);
	}

	serial_puts("HW_SCAN_START CPUID_MAX=");
	serial_put_hex32(eax);
	serial_puts(" APIC=");
	serial_putc(((edx & (1U << 9)) != 0U) ? '1' : '0');
	serial_puts(" X2APIC=");
	serial_putc(((ecx & (1U << 21)) != 0U) ? '1' : '0');
	serial_puts("\r\n");

	pci_walk_bus_range((unsigned char) 0U, (unsigned char) 0U, 0U);

	vga_update_status_bar("COMPLETE", g_pci_found_total, 0U);
	serial_puts("HW_SCAN_DONE TOTAL=");
	serial_put_uint(g_pci_found_total);
	serial_puts("\r\n");
}

/* ------------------------------------------------------------------------- */
/* Kernel Main Body                                                          */
/* ------------------------------------------------------------------------- */

__attribute__((used))
static void kmain_body(unsigned long boot_drive) {
	unsigned long effective_drive = boot_drive;
	struct zevo_rtc_time rtc;
	char cpu_brand[52];
	unsigned int prev_sec;
	unsigned int cur_sec;
	unsigned int spin_count = 0U;
	unsigned int i;

	g_bss_dirty = 0U;
	for (i = 0U; i < (unsigned int) sizeof(g_bss_probe); i += 1U) {
		if (g_bss_probe[i] != 0U) {
			g_bss_dirty = 1U;
		}
		g_bss_probe[i] = (unsigned char) (0xA0U + i);
	}

	probe_simd_caps(&g_simd_caps);

	g_gov.state = ZEVO_FSM_INIT;
	g_gov.rank_level = 2U;

	mem_write_u8(BOOT_STAGE_STATUS_ADDR, (unsigned char) 'K');
	VGA_TEXT_BASE[16] = (unsigned short) 0x2F4BU; /* 'K' */
	VGA_TEXT_BASE[17] = (unsigned short) 0x2F36U; /* '6' */
	VGA_TEXT_BASE[18] =
			(g_bss_dirty == 0U) ?
					(unsigned short) 0x2F42U : (unsigned short) 0x4F42U; /* 'B' */

	if (effective_drive == 0UL) {
		effective_drive = (unsigned long) mem_read_u8(BOOT_DRIVE_ADDR);
	} else {
		mem_write_u8(BOOT_DRIVE_ADDR,
				(unsigned char) (effective_drive & 0xFFUL));
	}

	g_rtc_ticks = 0U;

	serial_puts("KMAIN_64 ");
	serial_puts((g_bss_dirty == 0U) ? "BSS_OK" : "BSS_DIRTY");
	serial_puts(" AVX=");
	serial_putc(g_simd_caps.has_avx ? '1' : '0');
	serial_puts(" AVX2=");
	serial_putc(g_simd_caps.has_avx2 ? '1' : '0');
	serial_puts(" AVX512=");
	serial_putc(g_simd_caps.has_avx512f ? '1' : '0');
	serial_puts("\r\n");

	cmos_read_rtc(&rtc);
	prev_sec = rtc.second;
	cpu_read_brand_string(cpu_brand, (unsigned int) sizeof(cpu_brand));

	serial_puts("CPU_BRAND=");
	serial_puts(cpu_brand);
	serial_puts("\r\n");
	serial_emit_rtc_line("CMOS_RTC=", &rtc);

	vga_clear_screen(VGA_ATTR_DEV_NORM);
	vga_draw_banner_and_rtc(effective_drive, &rtc);
	vga_draw_cpu_bar(cpu_brand);
	vga_update_status_bar("INIT", 0U, 0U);
	vga_update_governor_bar(&g_gov, &g_simd_caps);

	for (i = 0U; i < ZEVO_WARMUP_TICKS; i += 1U) {
		step_governor(&g_gov, &g_simd_caps, 1);
	}
	vga_update_governor_bar(&g_gov, &g_simd_caps);

	zevo_dynamic_hw_scan();

	for (;;) {
		spin_count += 1U;
		if ((spin_count & 0x1FFFU) == 0U) {
			vga_update_live_spinner(spin_count >> 13);
		}

		cur_sec = cmos_read_raw_second(0);
		if (cur_sec != prev_sec) {
			cmos_read_rtc(&rtc);
			prev_sec = rtc.second;
			g_rtc_ticks += 1U;
			step_governor(&g_gov, &g_simd_caps, 1);
			vga_render_rtc_clock_inplace(&rtc);
			vga_update_live_ticks(g_rtc_ticks);
			vga_update_governor_bar(&g_gov, &g_simd_caps);
			serial_emit_rtc_line("CMOS_TICK ", &rtc);
		}
	}
}
