# xeno_gemv.s - XENO in-register GEMV in pure x86-64 assembly (GAS, Intel).
# No CRT, no libc: entry point only, kernel32 for file I/O and exit.
# Reads bundle.bin (written by dump_stream.c), decodes the lossless stream in
# registers and prints: float bits (8 hex) | elapsed ticks (16) | frequency (16).
.intel_syntax noprefix
.global _start
.extern CreateFileA
.extern ReadFile
.extern VirtualAlloc
.extern GetStdHandle
.extern WriteFile
.extern ExitProcess
.extern QueryPerformanceCounter
.extern QueryPerformanceFrequency

.macro DEC8 soff, acc, xoff
    vmovq xmm0, [r11 + \soff + 4]
    vpmovzxbd ymm0, xmm0
    vmovd xmm1, [r11 + \soff]
    vpand xmm2, xmm1, xmm5
    vpsrlw xmm3, xmm1, 4
    vpand xmm3, xmm3, xmm5
    vpunpcklbw xmm4, xmm2, xmm3
    vpmovzxbd ymm4, xmm4
    vpor ymm4, ymm4, ymm13
    vpshufb ymm4, ymm12, ymm4
    vpand ymm1, ymm0, ymm14
    vpslld ymm1, ymm1, 24
    vpslld ymm2, ymm4, 23
    vpor ymm1, ymm1, ymm2
    vpand ymm2, ymm0, ymm15
    vpslld ymm2, ymm2, 16
    vpor ymm1, ymm1, ymm2
    vfmadd231ps \acc, ymm1, [rax + \xoff]
.endm

.section .text
_start:
    sub rsp, 0x48

    lea rcx, [rip + fname]
    mov edx, 0x80000000
    mov r8d, 1
    xor r9d, r9d
    mov qword ptr [rsp + 0x20], 3
    mov qword ptr [rsp + 0x28], 0x80
    mov qword ptr [rsp + 0x30], 0
    call CreateFileA
    mov rbx, rax

    xor ecx, ecx
    mov edx, 0x40000000
    mov r8d, 0x3000
    mov r9d, 4
    call VirtualAlloc
    mov r12, rax

    mov rcx, rbx
    mov rdx, r12
    mov r8d, 0x40000000
    lea r9, [rip + nread]
    mov qword ptr [rsp + 0x20], 0
    call ReadFile

    # parse bundle: n | nesc | pad | lut[16] | stream | x | esc_idx | esc_e
    mov r13, [r12]
    mov r14d, [r12 + 8]
    lea rax, [r12 + 16]
    lea rdi, [r12 + 32]
    mov rcx, r13
    shr rcx, 3
    lea rcx, [rcx + rcx*2]
    shl rcx, 2
    lea rsi, [rdi + rcx]
    lea rbx, [rsi + r13*4]
    lea r9, [rbx + r14*4]

    vmovdqu xmm12, [rax]
    vinserti128 ymm12, ymm12, xmm12, 1
    vpbroadcastd ymm13, [rip + c_hi_bytes]
    vpbroadcastd ymm14, [rip + c_m80]
    vpbroadcastd ymm15, [rip + c_m7f]
    vmovdqu xmm5, [rip + c_nib]

    lea rcx, [rip + t0]
    call QueryPerformanceCounter
    lea r9, [rbx + r14*4]
    mov r15d, 10
.rep:
    vxorps ymm8, ymm8, ymm8
    vxorps ymm9, ymm9, ymm9
    vxorps ymm10, ymm10, ymm10
    vxorps ymm11, ymm11, ymm11
    xor rcx, rcx
    mov r10, r13
    sub r10, 32
    mov r11, rdi
.loop32:
    cmp rcx, r10
    ja .done
    lea rax, [rsi + rcx*4]
    DEC8 0, ymm8, 0
    DEC8 12, ymm9, 32
    DEC8 24, ymm10, 64
    DEC8 36, ymm11, 96
    add rcx, 32
    add r11, 48
    jmp .loop32
.done:
    vaddps ymm8, ymm8, ymm9
    vaddps ymm10, ymm10, ymm11
    vaddps ymm8, ymm8, ymm10
    vmovups [rip + tmp8], ymm8
    movss xmm0, [rip + tmp8]
    addss xmm0, [rip + tmp8 + 4]
    addss xmm0, [rip + tmp8 + 8]
    addss xmm0, [rip + tmp8 + 12]
    addss xmm0, [rip + tmp8 + 16]
    addss xmm0, [rip + tmp8 + 20]
    addss xmm0, [rip + tmp8 + 24]
    addss xmm0, [rip + tmp8 + 28]

    xor r10, r10
.esc:
    cmp r10, r14
    jae .esc_done
    mov edx, [rbx + r10*4]
    movzx ecx, byte ptr [r9 + r10]
    mov eax, edx
    shr eax, 3
    lea eax, [rax + rax*2]
    shl eax, 2
    mov r8d, edx
    and r8d, 7
    add eax, 4
    add eax, r8d
    movzx r8d, byte ptr [rdi + rax]
    mov r11d, r8d
    shr r11d, 7
    shl r11d, 31
    and r8d, 0x7F
    shl r8d, 16
    or r11d, r8d
    mov eax, ecx
    shl eax, 23
    or eax, r11d
    movd xmm1, r11d
    movd xmm2, eax
    subps xmm2, xmm1
    lea r11, [rsi + rdx*4]
    mulss xmm2, [r11]
    addss xmm0, xmm2
    inc r10
    jmp .esc
.esc_done:
    dec r15d
    jnz .rep

    vmovd [rip + resbits], xmm0
    lea rcx, [rip + t1]
    call QueryPerformanceCounter
    lea rcx, [rip + freq]
    call QueryPerformanceFrequency

    # output: 8 hex float bits | 16 hex elapsed | 16 hex freq
    mov eax, [rip + resbits]
    shl rax, 32
    mov ecx, 8
    lea rdi, [rip + hexbuf]
    call hex64
    mov rax, [rip + t1]
    sub rax, [rip + t0]
    mov ecx, 16
    call hex64
    mov rax, [rip + freq]
    mov ecx, 16
    call hex64
    mov byte ptr [rdi], 10

    mov ecx, -11
    call GetStdHandle
    mov rcx, rax
    lea rdx, [rip + hexbuf]
    mov r8d, 41
    lea r9, [rip + written]
    mov qword ptr [rsp + 0x20], 0
    call WriteFile

    xor ecx, ecx
    call ExitProcess

# rax = value, ecx = digits, rdi = dest (advanced)
hex64:
    mov rdx, rax
    shr rdx, 60
    cmp edx, 10
    jb .d
    add edx, 39
.d:
    add edx, '0'
    mov [rdi], dl
    inc rdi
    shl rax, 4
    dec ecx
    jnz hex64
    ret

.section .data
fname:      .asciz "bundle.bin"
c_hi_bytes: .long 0x80808000
c_m80:      .long 0x80
c_m7f:      .long 0x7F
c_nib:      .byte 0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F
hexbuf:     .space 48

.section .bss
.align 32
tmp8:    .space 32
written: .quad 0
nread:   .quad 0
t0:      .quad 0
resbits: .quad 0
t1:      .quad 0
freq:    .quad 0
