# xeno_layer.s - XENO layer in pure x86-64 assembly (GAS, Intel), AVX2.
# matmul (row GEMV) -> softmax (poly exp) -> argmax + categorical sampling.
# No CRT, no libc: entry point only, kernel32 for file I/O and exit.
# Prints 4 hex floats: argmax | sample | normalized sum | p[sample]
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

    # bundle: rows(0) cols(8) nesc(16) pad(20) lut(24) stream(40) x esc_idx esc_e
    mov r13, [r12]
    mov r14, [r12 + 8]
    mov r15d, [r12 + 16]
    lea rax, [r12 + 24]
    lea rdi, [r12 + 40]
    mov rcx, r13
    imul rcx, r14
    shr rcx, 3
    lea rcx, [rcx + rcx*2]
    shl rcx, 2
    lea rsi, [rdi + rcx]
    lea rbx, [rsi + r14*4]
    lea r9, [rbx + r15*4]

    vmovdqu xmm12, [rax]
    vinserti128 ymm12, ymm12, xmm12, 1
    vpbroadcastd ymm13, [rip + c_hi_bytes]
    vpbroadcastd ymm14, [rip + c_m80]
    vpbroadcastd ymm15, [rip + c_m7f]
    vmovdqu xmm5, [rip + c_nib]

    xor ebp, ebp            # row
    xor r11d, r11d          # escape cursor
.rowloop:
    cmp rbp, r13
    jae .rowdone
    mov rax, r14
    shr rax, 3
    lea rax, [rax + rax*2]
    shl rax, 2
    imul rax, rbp
    lea r10, [rdi + rax]     # row stream base
    vxorps ymm8, ymm8, ymm8
    vxorps ymm9, ymm9, ymm9
    vxorps ymm10, ymm10, ymm10
    vxorps ymm11, ymm11, ymm11
    xor ecx, ecx
    mov rdx, r14
    sub rdx, 32
.inner:
    cmp rcx, rdx
    ja .innerdone
    lea rax, [rsi + rcx*4]
    DEC8 0, ymm8, 0
    DEC8 12, ymm9, 32
    DEC8 24, ymm10, 64
    DEC8 36, ymm11, 96
    add rcx, 32
    add r10, 48
    jmp .inner
.innerdone:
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
.escrow:
    cmp r11, r15
    jae .escrowdone
    mov edx, [rbx + r11*4]
    mov rax, rbp
    imul rax, r14
    cmp rdx, rax
    jb .escrowdone
    lea r8, [rax + r14]
    cmp rdx, r8
    jae .escrowdone
    mov eax, edx
    shr eax, 3
    lea eax, [rax + rax*2]
    shl eax, 2
    mov r8d, edx
    and r8d, 7
    add eax, 4
    add eax, r8d
    movzx r8d, byte ptr [rdi + rax]   # M[idx]
    mov eax, r8d
    shr eax, 7
    shl eax, 31
    mov ecx, r8d
    and ecx, 0x7F
    shl ecx, 16
    or eax, ecx                      # uw
    movzx ecx, byte ptr [r9 + r11]
    shl ecx, 23
    or ecx, eax                      # ur
    movd xmm1, eax
    movd xmm2, ecx
    subps xmm2, xmm1
    mov rax, rbp
    imul rax, r14
    sub rdx, rax
    mulss xmm2, [rsi + rdx*4]
    addss xmm0, xmm2
    inc r11
    jmp .escrow
.escrowdone:
    lea rax, [rip + ybuf]
    movss [rax + rbp*4], xmm0
    inc rbp
    jmp .rowloop
.rowdone:

    # softmax over ybuf
    lea rsi, [rip + ybuf]
    movss xmm0, [rsi]
    mov ecx, 1
.maxl:
    cmp rcx, r13
    jae .maxd
    movss xmm1, [rsi + rcx*4]
    maxss xmm0, xmm1
    inc rcx
    jmp .maxl
.maxd:
    movaps xmm6, xmm0
    lea rdi, [rip + pbuf]
    xorps xmm7, xmm7
    xor ecx, ecx
.expl:
    cmp rcx, r13
    jae .expd
    movss xmm0, [rsi + rcx*4]
    subss xmm0, xmm6
    call expf_approx
    movss [rdi + rcx*4], xmm0
    addss xmm7, xmm0
    inc rcx
    jmp .expl
.expd:
    xorps xmm6, xmm6
    xor ecx, ecx
.norml:
    cmp rcx, r13
    jae .normd
    movss xmm0, [rdi + rcx*4]
    divss xmm0, xmm7
    movss [rdi + rcx*4], xmm0
    addss xmm6, xmm0
    inc rcx
    jmp .norml
.normd:

    # argmax over ybuf
    xor ecx, ecx
    xor edx, edx
    movss xmm0, [rsi]
.argl:
    inc rcx
    cmp rcx, r13
    jae .argd
    movss xmm1, [rsi + rcx*4]
    comiss xmm1, xmm0
    jbe .argl
    movaps xmm0, xmm1
    mov edx, ecx
    jmp .argl
.argd:
    lea rax, [rip + argmax]
    mov [rax], edx

    # categorical sample: xorshift32, u = (state>>8)/2^24, walk the CDF
    mov eax, 0x12345678
    mov edx, eax
    shl edx, 13
    xor eax, edx
    mov edx, eax
    shr edx, 17
    xor eax, edx
    mov edx, eax
    shl edx, 5
    xor eax, edx
    shr eax, 8
    cvtsi2ss xmm0, eax
    mulss xmm0, [rip + inv2p24]
    mulss xmm0, xmm6
    xor ecx, ecx
    xorps xmm1, xmm1
.walk:
    movss xmm2, [rdi + rcx*4]
    addss xmm1, xmm2
    comiss xmm1, xmm0
    jae .found
    inc rcx
    cmp rcx, r13
    jb .walk
    dec rcx
.found:
    lea rax, [rip + samp]
    mov [rax], ecx
    movss xmm3, [rdi + rcx*4]

    # output: argmax | sample | sum | p[sample] as 8 hex digits each
    lea rdi, [rip + hexbuf]
    lea rax, [rip + argmax]
    mov eax, [rax]
    shl rax, 32
    mov ecx, 8
    call hex64
    lea rax, [rip + samp]
    mov eax, [rax]
    shl rax, 32
    mov ecx, 8
    call hex64
    movd eax, xmm6
    shl rax, 32
    mov ecx, 8
    call hex64
    movd eax, xmm3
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

# xmm0 = x -> xmm0 = exp(x); clobbers eax, xmm1-3
expf_approx:
    mulss xmm0, [rip + log2e]
    cvtss2si eax, xmm0
    cmp eax, -126
    jge .nok
    mov eax, -126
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
fname:      .asciz "layer.bin"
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
inv2p24:    .float 5.960464477539063e-08
hexbuf:     .space 48

.section .bss
.align 32
tmp8:    .space 32
ybuf:    .space 1024
pbuf:    .space 1024
argmax:  .quad 0
samp:    .quad 0
written: .quad 0
nread:   .quad 0
