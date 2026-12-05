# xeno_block.s - MLP transformer block in pure x86-64 assembly (GAS, Intel).
# h = LN(x)*gamma+beta ; g = W1 h ; g = GELU(g) ; y = W2 g ; out = x + y
# No CRT, no libc: entry point only, kernel32 for file I/O and exit.
# Prints 4 hex floats: sum | min | max | argmax
.intel_syntax noprefix
.global _start
.extern CreateFileA
.extern ReadFile
.extern VirtualAlloc
.extern GetStdHandle
.extern WriteFile
.extern ExitProcess

.macro DEC8 soff, acc, xoff
    vmovq xmm0, [r10 + \soff + 4]
    vpmovzxbd ymm0, xmm0
    vmovd xmm1, [r10 + \soff]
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

    # bundle: d(0) dff(8) nesc(16) pad(20) lut(24) stream(40) x gamma beta esc_idx esc_e
    mov r13, [r12]
    mov r14, [r12 + 8]
    mov r15d, [r12 + 16]
    lea rax, [r12 + 24]
    vmovdqu xmm12, [rax]
    lea rdi, [r12 + 40]
    mov [rip + streambase], rdi
    mov rcx, r13
    imul rcx, r14
    shl rcx, 1              # 2*d*dff weights
    shr rcx, 3
    lea rcx, [rcx + rcx*2]
    shl rcx, 2              # stream bytes
    lea rsi, [rdi + rcx]     # x
    mov [rip + xbase], rsi
    lea rax, [rsi + r13*4]
    mov [rip + gbase], rax
    lea rcx, [rax + r13*4]
    mov [rip + bbase], rcx
    lea rbx, [rcx + r13*4]   # esc_idx
    lea r9, [rbx + r15*4]    # esc_e
    vinserti128 ymm12, ymm12, xmm12, 1
    vpbroadcastd ymm13, [rip + c_hi_bytes]
    vpbroadcastd ymm14, [rip + c_m80]
    vpbroadcastd ymm15, [rip + c_m7f]
    vmovdqu xmm5, [rip + c_nib]
    mov qword ptr [rip + cur], 0

    # ---- LayerNorm -> hbuf ----
    mov rsi, [rip + xbase]
    xorps xmm0, xmm0
    xor ecx, ecx
.ln_sum:
    cmp rcx, r13
    jae .ln_sumd
    addss xmm0, [rsi + rcx*4]
    inc rcx
    jmp .ln_sum
.ln_sumd:
    cvtsi2ss xmm1, r13
    divss xmm0, xmm1
    movaps xmm6, xmm0        # mean
    xorps xmm7, xmm7
    xor ecx, ecx
.ln_var:
    cmp rcx, r13
    jae .ln_vard
    movss xmm0, [rsi + rcx*4]
    subss xmm0, xmm6
    mulss xmm0, xmm0
    addss xmm7, xmm0
    inc rcx
    jmp .ln_var
.ln_vard:
    cvtsi2ss xmm1, r13
    divss xmm7, xmm1
    addss xmm7, [rip + eps]
    sqrtss xmm7, xmm7
    movss xmm1, [rip + one]
    divss xmm1, xmm7        # inv std
    lea rdi, [rip + hbuf]
    mov rsi, [rip + xbase]
    mov r8, [rip + gbase]
    mov r9, [rip + bbase]
    xor ecx, ecx
.ln_out:
    cmp rcx, r13
    jae .ln_outd
    movss xmm0, [rsi + rcx*4]
    subss xmm0, xmm6
    mulss xmm0, xmm1
    mulss xmm0, [r8 + rcx*4]
    addss xmm0, [r9 + rcx*4]
    movss [rdi + rcx*4], xmm0
    inc rcx
    jmp .ln_out
.ln_outd:

    # ---- g = W1 h (dff rows of d) ----
    lea r9, [rbx + r15*4]
    xor ebp, ebp
.w1_row:
    cmp rbp, r14
    jae .w1_done
    mov rdi, [rip + streambase]
    mov rax, rbp
    imul rax, r13
    mov [rip + rowbase], rax
    mov [rip + rowlen], r13
    mov rcx, r13
    shr rcx, 3
    lea rcx, [rcx + rcx*2]
    shl rcx, 2
    imul rcx, rbp
    lea r10, [rdi + rcx]
    lea rsi, [rip + hbuf]
    mov rdx, r13
    call gemv_row
    lea rax, [rip + gbuf]
    movss [rax + rbp*4], xmm0
    inc rbp
    jmp .w1_row
.w1_done:

    # ---- GELU(g) = g / (1 + exp(-1.702 g)) ----
    lea rdi, [rip + gbuf]
    xor ecx, ecx
.gelu:
    cmp rcx, r14
    jae .gelu_done
    movss xmm1, [rdi + rcx*4]
    mulss xmm1, [rip + m1p702]
    movaps xmm0, xmm1
    call expf_approx
    addss xmm0, [rip + one]
    movss xmm1, [rdi + rcx*4]
    divss xmm1, xmm0
    movss [rdi + rcx*4], xmm1
    inc rcx
    jmp .gelu
.gelu_done:

    # ---- y = W2 g (d rows of dff) ----
    xor ebp, ebp
.w2_row:
    cmp rbp, r13
    jae .w2_done
    mov rax, r14
    imul rax, r13            # d*dff
    mov rcx, rbp
    imul rcx, r14
    add rax, rcx
    mov [rip + rowbase], rax
    mov [rip + rowlen], r14
    mov rdi, [rip + streambase]
    mov rax, r13
    imul rax, r14
    shr rax, 3
    lea rax, [rax + rax*2]
    shl rax, 2               # stream offset of W2
    lea r10, [rdi + rax]
    mov rcx, r14
    shr rcx, 3
    lea rcx, [rcx + rcx*2]
    shl rcx, 2
    imul rcx, rbp
    add r10, rcx
    lea rsi, [rip + gbuf]
    mov rdx, r14
    call gemv_row
    lea rax, [rip + ybuf]
    movss [rax + rbp*4], xmm0
    inc rbp
    jmp .w2_row
.w2_done:

    # ---- out = x + y, stats ----
    mov rsi, [rip + xbase]
    lea rdi, [rip + ybuf]
    lea r8, [rip + obuf]
    xorps xmm0, xmm0        # sum
    movss xmm1, [rdi]       # min = y[0]+x[0]
    addss xmm1, [rsi]
    movaps xmm2, xmm1       # max
    xor edx, edx           # argmax
    xor ecx, ecx
.outl:
    cmp rcx, r13
    jae .outd
    movss xmm3, [rsi + rcx*4]
    addss xmm3, [rdi + rcx*4]
    movss [r8 + rcx*4], xmm3
    addss xmm0, xmm3
    comiss xmm3, xmm1
    jae .nomn
    movaps xmm1, xmm3
.nomn:
    comiss xmm3, xmm2
    jbe .nomx
    movaps xmm2, xmm3
    mov edx, ecx
.nomx:
    inc rcx
    jmp .outl
.outd:
    mov [rip + amax], edx
    movaps xmm4, xmm1       # min
    movaps xmm5, xmm2       # max

    # output: sum | min | max | argmax
    lea rdi, [rip + hexbuf]
    movd eax, xmm0
    shl rax, 32
    mov ecx, 8
    call hex64
    movd eax, xmm4
    shl rax, 32
    mov ecx, 8
    call hex64
    movd eax, xmm5
    shl rax, 32
    mov ecx, 8
    call hex64
    lea rax, [rip + amax]
    mov eax, [rax]
    shl rax, 32
    mov ecx, 8
    call hex64
    mov byte ptr [rdi], 10
    mov ecx, -11
    call GetStdHandle
    mov rcx, rax
    lea rdx, [rip + hexbuf]
    mov r8d, 33
    lea r9, [rip + written]
    mov qword ptr [rsp + 0x20], 0
    call WriteFile
    xor ecx, ecx
    call ExitProcess

# ---- gemv_row: r10 = row stream, rsi = vector, rdx = len (mult of 32) ----
# uses rowbase/rowlen/cur from .bss ; returns xmm0 ; preserves rdi rbx r9 r12-r15 rsi
gemv_row:
    vxorps ymm8, ymm8, ymm8
    vxorps ymm9, ymm9, ymm9
    vxorps ymm10, ymm10, ymm10
    vxorps ymm11, ymm11, ymm11
    xor ecx, ecx
    mov r8, rdx
    sub r8, 32
.grl:
    cmp rcx, r8
    ja .grd
    lea rax, [rsi + rcx*4]
    DEC8 0, ymm8, 0
    DEC8 12, ymm9, 32
    DEC8 24, ymm10, 64
    DEC8 36, ymm11, 96
    add rcx, 32
    add r10, 48
    jmp .grl
.grd:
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
.gre:
    mov r11, [rip + cur]
    cmp r11, r15
    jae .gred
    mov edx, [rbx + r11*4]
    mov rax, [rip + rowbase]
    cmp rdx, rax
    jb .gred
    mov rcx, rax
    add rcx, [rip + rowlen]
    cmp rdx, rcx
    jae .gred
    mov eax, edx
    shr eax, 3
    lea eax, [rax + rax*2]
    shl eax, 2
    mov r8d, edx
    and r8d, 7
    add eax, 4
    add eax, r8d
    movzx r8d, byte ptr [rdi + rax]
    mov eax, r8d
    shr eax, 7
    shl eax, 31
    mov ecx, r8d
    and ecx, 0x7F
    shl ecx, 16
    or eax, ecx
    movzx ecx, byte ptr [r9 + r11]
    shl ecx, 23
    or ecx, eax
    movd xmm1, eax
    movd xmm2, ecx
    subps xmm2, xmm1
    mov rax, [rip + rowbase]
    sub rdx, rax
    mulss xmm2, [rsi + rdx*4]
    addss xmm0, xmm2
    inc r11
    mov [rip + cur], r11
    jmp .gre
.gred:
    ret

# xmm0 = x -> exp(x); clobbers eax, xmm1-3
expf_approx:
    mulss xmm0, [rip + log2e]
    cvtss2si eax, xmm0
    cmp eax, -126
    jge .lo_ok
    mov eax, -126
    xorps xmm0, xmm0
    jmp .fset
.lo_ok:
    cmp eax, 127
    jle .nok
    mov eax, 127
    xorps xmm0, xmm0
    jmp .fset
.nok:
    cvtsi2ss xmm1, eax
    subss xmm0, xmm1
.fset:
    movss xmm2, [rip + c5]
    mulss xmm2, xmm0
    addss xmm2, [rip + c4]
    mulss xmm2, xmm0
    addss xmm2, [rip + c3]
    mulss xmm2, xmm0
    addss xmm2, [rip + c2]
    mulss xmm2, xmm0
    addss xmm2, [rip + c1]
    mulss xmm2, xmm0
    addss xmm2, [rip + c0]
    add eax, 127
    shl eax, 23
    movd xmm3, eax
    mulss xmm2, xmm3
    movaps xmm0, xmm2
    ret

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
fname:      .asciz "block.bin"
c_hi_bytes: .long 0x80808000
c_m80:      .long 0x80
c_m7f:      .long 0x7F
c_nib:      .byte 0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F,0x0F
log2e:      .float 1.4426950408889634
c0:         .float 1.0
c1:         .float 0.6931471805599453
c2:         .float 0.2402265069591007
c3:         .float 0.0555041086648216
c4:         .float 0.0096181291076285
c5:         .float 0.0013333558146428
one:        .float 1.0
eps:        .float 1e-5
m1p702:     .float -1.702
hexbuf:     .space 48

.section .bss
.align 32
tmp8:    .space 32
hbuf:    .space 1024
gbuf:    .space 1024
ybuf:    .space 1024
obuf:    .space 1024
streambase: .quad 0
xbase:   .quad 0
gbase:   .quad 0
bbase:   .quad 0
rowbase: .quad 0
rowlen:  .quad 0
cur:     .quad 0
amax:    .quad 0
written: .quad 0
nread:   .quad 0
