/* zevo_csrtos_stage03.c — Stage 03 pure 64-bit long-mode stage calling kmain
 * Target: ZEVO-CSRTOS (SIGNATURE=0x6F76657A), x86_64 long mode
 * Hardware anchor: AMD Ryzen 5 7520U / IdeaPad 1 15AMN7 (82X5, KSCN35WW)
 */

#include <stdint.h>

extern void kmain(uint64_t boot_drive);

__attribute__((section(".stage03_entry"), naked, used)) void stage03_entry(void) {
	__asm__ __volatile__ (
			".code64\n\t"
			".type stage03_entry, @function\n\t"

			/* 1. Lock interrupts, load 64-bit data segments (0x10), set 64-bit stack */
			"    cli\n\t"
			"    movw $0x10, %%ax\n\t"
			"    movw %%ax, %%ds\n\t"
			"    movw %%ax, %%es\n\t"
			"    movw %%ax, %%fs\n\t"
			"    movw %%ax, %%gs\n\t"
			"    movw %%ax, %%ss\n\t"
			"    movq $0x0000000000080000, %%rsp\n\t"
			"    cld\n\t"

			/* 2. Preserve non-zero boot drive DL in [0x0500] and stage marker '3' at [0x0501] */
			"    testb %%dl, %%dl\n\t"
			"    jz   .L_s03_keep_dl\n\t"
			"    movb %%dl, 0x0500\n\t"
			".L_s03_keep_dl:\n\t"
			"    movb $'3', 0x0501\n\t"

			/* 3. VGA diagnostic "64" at 0x000B801C..0x000B801F (green/white attr 0x2F) */
			"    movw $0x2F36, 0x000B801C\n\t"
			"    movw $0x2F34, 0x000B801E\n\t"

			/* 4. Bounded UART "64" on COM1 (0x3F8) so missing UART hardware cannot hang */
			"    movb $'6', %%dil\n\t"
			"    call .L_s03_uart_putc64\n\t"
			"    movb $'4', %%dil\n\t"
			"    call .L_s03_uart_putc64\n\t"

			/* 5. Pass boot drive in RDI (SysV AMD64 ABI arg1) and call kmain */
			"    movzbl 0x0500, %%edi\n\t"
			"    movabsq %[kmain_fn], %%rax\n\t"
			"    call *%%rax\n\t"

			/* 6. Safe halt loop if kmain ever returns */
			".L_s03_halt64:\n\t"
			"    cli\n\t"
			"    hlt\n\t"
			"    jmp .L_s03_halt64\n\t"

			/* Bounded COM1 TX helper: DIL = character byte */
			".L_s03_uart_putc64:\n\t"
			"    pushq %%rax\n\t"
			"    pushq %%rcx\n\t"
			"    pushq %%rdx\n\t"
			"    movl $65536, %%ecx\n\t"
			"    movw $0x03FD, %%dx\n\t"
			".L_s03_uart_wait64:\n\t"
			"    inb  %%dx, %%al\n\t"
			"    testb $0x20, %%al\n\t"
			"    jnz  .L_s03_uart_tx64\n\t"
			"    decl %%ecx\n\t"
			"    jnz  .L_s03_uart_wait64\n\t"
			"    jmp  .L_s03_uart_done64\n\t"
			".L_s03_uart_tx64:\n\t"
			"    movw $0x03F8, %%dx\n\t"
			"    movb %%dil, %%al\n\t"
			"    outb %%al, %%dx\n\t"
			".L_s03_uart_done64:\n\t"
			"    popq %%rdx\n\t"
			"    popq %%rcx\n\t"
			"    popq %%rax\n\t"
			"    ret\n\t"
			:
			: [kmain_fn] "i" (kmain)
			: "memory", "cc", "rax", "rcx", "rdx", "rdi"
	);
}
