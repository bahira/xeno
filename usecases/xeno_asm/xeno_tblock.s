# xeno_tblock.s - full transformer block + token loop with KV cache, pure asm.
# per token: h=LN1(x); q=Wq h; k=Wk h; v=Wv h; cache; heads softmax(q K^T/sqrt(hd)) V;
#            x += Wo o; h=LN2(x); g=W1 h; g=GELU(g); x += W2 g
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

    # bundle: T(0) d(8) H(16) dff(24) nesc(32) lut(40) stream(56) x0 g1 b1 g2 b2 esc
    mov r13, [r12]
    mov r14, [r12 + 8]
    mov r15, [r12 + 16]
    mov rax, [r12 + 24]
    mov [rip + dffv], rax
    mov rax, [r12 + 32]
    mov [rip + nb], rax
    mov rax, [r12 + 40]
    mov [rip + nescp], rax
    mov rax, [r12 + 48]
    mov [rip + plen], rax
    lea rax, [r12 + 56]
    lea rdi, [r12 + 72]
    mov [rip + streambase], rdi
    mov rcx, r14
    imul rcx, r14
    mov [rip + d2], rcx
    shl rcx, 2                     # 4 d^2
    mov rdx, [rip + dffv]
    imul rdx, r14
    shl rdx, 1                     # 2 d dff
    add rcx, rdx
    mov [rip + blockw], rcx
    imul rcx, [rip + nb]
    lea rcx, [rcx + rcx*2]
    shr rcx, 1                     # stream bytes = NB*n*3/2
    lea rsi, [rdi + rcx]
    mov [rip + x0p], rsi
    lea rcx, [rsi + r14*4]
    mov [rip + lnbase], rcx
    mov [rip + g1p], rcx
    lea rcx, [rcx + r14*4]
    mov [rip + b1p], rcx
    lea rcx, [rcx + r14*4]
    mov [rip + g2p], rcx
    lea rcx, [rcx + r14*4]
    mov [rip + b2p], rcx
    mov rdx, [rip + nb]
    imul rdx, r14
    shl rdx, 4                     # NB*4*d*4 bytes of LN params
    mov rcx, [rip + lnbase]
    add rcx, rdx
    mov [rip + ep], rcx             # E (d x d floats)
    mov rdx, r14
    imul rdx, r14
    shl rdx, 2
    add rcx, rdx
    mov [rip + promptp], rcx
    add rcx, [rip + plen]
    mov rbx, rcx                   # esc_idx
    mov rcx, [rip + nescp]
    lea r9, [rbx + rcx*4]           # esc_e

    vmovdqu xmm12, [rax]
    vinserti128 ymm12, ymm12, xmm12, 1
    vpbroadcastd ymm13, [rip + c_hi_bytes]
    vpbroadcastd ymm14, [rip + c_m80]
    vpbroadcastd ymm15, [rip + c_m7f]
    vmovdqu xmm5, [rip + c_nib]

    # xbuf = x0
    mov rsi, [rip + x0p]
    lea rdi, [rip + xbuf]
    mov rcx, r14
    rep movsd

    mov qword ptr [rip + tcur], 0
    mov dword ptr [rip + rng], 0x12345678
.Ltok:
    mov rax, [rip + tcur]
    cmp rax, r13
    jae .Ltokdone
    mov qword ptr [rip + bcur], 0
.Lblk:
    mov rax, [rip + bcur]
    cmp rax, [rip + nb]
    jae .Lblkd
    mov rcx, rax
    imul rcx, r13
    imul rcx, r14
    lea rdx, [rip + kcache]
    lea rdx, [rdx + rcx*4]
    mov [rip + kbase], rdx
    lea rdx, [rip + vcache]
    lea rdx, [rdx + rcx*4]
    mov [rip + vbase], rdx
    mov rdx, [rip + bcur]
    imul rdx, [rip + blockw]
    mov [rip + bwoff], rdx
    mov rdx, [rip + bcur]
    imul rdx, r14
    shl rdx, 2                     # b*d*4
    mov rax, [rip + lnbase]
    add rax, rdx
    mov [rip + g1p], rax
    mov rcx, [rip + nb]
    imul rcx, r14
    shl rcx, 2                     # NB*d*4
    add rax, rcx
    mov [rip + b1p], rax
    add rax, rcx
    mov [rip + g2p], rax
    add rax, rcx
    mov [rip + b2p], rax

    # LN1
    lea rax, [rip + xbuf]
    mov [rip + lnx], rax
    mov rax, [rip + g1p]
    mov [rip + lng], rax
    mov rax, [rip + b1p]
    mov [rip + lnb], rax
    lea rax, [rip + hbuf]
    mov [rip + lno], rax
    call ln

    # q = Wq h
    mov rax, r14
    mov [rip + rows], rax
    mov [rip + len], rax
    mov rax, [rip + bwoff]
    mov [rip + wbase], rax
    lea rax, [rip + qbuf]
    mov [rip + outp], rax
    lea rsi, [rip + hbuf]
    call proj1

    # k = Wk h -> kcache[t]
    mov rax, [rip + d2]
    add rax, [rip + bwoff]
    mov [rip + wbase], rax
    mov rax, [rip + kbase]
    mov rcx, [rip + tcur]
    imul rcx, r14
    lea rax, [rax + rcx*4]
    mov [rip + outp], rax
    lea rsi, [rip + hbuf]
    call proj1

    # v = Wv h -> vcache[t]
    mov rax, [rip + d2]
    add rax, rax
    add rax, [rip + bwoff]
    mov [rip + wbase], rax
    mov rax, [rip + vbase]
    mov rcx, [rip + tcur]
    imul rcx, r14
    lea rax, [rax + rcx*4]
    mov [rip + outp], rax
    lea rsi, [rip + hbuf]
    call proj1

    # hd / invsqrt
    mov rax, r14
    xor edx, edx
    div r15
    mov [rip + hd], rax
    cvtsi2ss xmm0, rax
    sqrtss xmm0, xmm0
    movss xmm1, [rip + one]
    divss xmm1, xmm0
    movss [rip + invsqrt], xmm1

    # attention over j<=t
    mov qword ptr [rip + hh], 0
.Lh:
    mov rax, [rip + hh]
    cmp rax, r15
    jae .Lhdone
    mov qword ptr [rip + jj], 0
.Lj:
    mov rax, [rip + jj]
    cmp rax, [rip + tcur]
    ja .Ljdone
    xorps xmm2, xmm2
    mov qword ptr [rip + uu], 0
.Lu:
    mov rax, [rip + uu]
    cmp rax, [rip + hd]
    jae .Ludone
    mov rcx, [rip + hh]
    imul rcx, [rip + hd]
    add rcx, rax
    lea rsi, [rip + qbuf]
    movss xmm3, [rsi + rcx*4]
    mov rdx, [rip + jj]
    imul rdx, r14
    add rdx, rcx
    mov rdi, [rip + kbase]
    mulss xmm3, [rdi + rdx*4]
    addss xmm2, xmm3
    inc qword ptr [rip + uu]
    jmp .Lu
.Ludone:
    mulss xmm2, [rip + invsqrt]
    lea rdi, [rip + sbuf]
    mov rax, [rip + jj]
    movss [rdi + rax*4], xmm2
    inc qword ptr [rip + jj]
    jmp .Lj
.Ljdone:
    mov rax, [rip + tcur]
    inc rax
    mov [rip + cnt], rax
    # softmax over cnt
    lea rsi, [rip + sbuf]
    movss xmm6, [rsi]
    mov ecx, 1
.Lmx:
    cmp rcx, [rip + cnt]
    jae .Lmxd
    movss xmm1, [rsi + rcx*4]
    maxss xmm6, xmm1
    inc rcx
    jmp .Lmx
.Lmxd:
    xorps xmm7, xmm7
    xor ecx, ecx
.Lex:
    cmp rcx, [rip + cnt]
    jae .Lexd
    movss xmm0, [rsi + rcx*4]
    subss xmm0, xmm6
    call expf_approx
    movss [rsi + rcx*4], xmm0
    addss xmm7, xmm0
    inc rcx
    jmp .Lex
.Lexd:
    xor ecx, ecx
.Lnm:
    cmp rcx, [rip + cnt]
    jae .Lnmd
    movss xmm0, [rsi + rcx*4]
    divss xmm0, xmm7
    movss [rsi + rcx*4], xmm0
    inc rcx
    jmp .Lnm
.Lnmd:
    mov qword ptr [rip + uu], 0
.Lot:
    mov rax, [rip + uu]
    cmp rax, [rip + hd]
    jae .Lotd
    xorps xmm2, xmm2
    mov qword ptr [rip + jj], 0
.Loj:
    mov rcx, [rip + jj]
    cmp rcx, [rip + cnt]
    jae .Lojd
    lea rdi, [rip + sbuf]
    movss xmm3, [rdi + rcx*4]
    mov rdx, rcx
    imul rdx, r14
    mov rcx, [rip + hh]
    imul rcx, [rip + hd]
    add rdx, rcx
    add rdx, rax
    mov rdi, [rip + vbase]
    mulss xmm3, [rdi + rdx*4]
    addss xmm2, xmm3
    inc qword ptr [rip + jj]
    jmp .Loj
.Lojd:
    mov rcx, [rip + hh]
    imul rcx, [rip + hd]
    add rcx, rax
    lea rdi, [rip + obuf]
    movss [rdi + rcx*4], xmm2
    inc qword ptr [rip + uu]
    jmp .Lot
.Lotd:
    inc qword ptr [rip + hh]
    jmp .Lh
.Lhdone:

    # x += Wo o
    mov rax, [rip + d2]
    lea rax, [rax + rax*2]
    add rax, [rip + bwoff]
    mov [rip + wbase], rax
    mov rax, r14
    mov [rip + rows], rax
    mov [rip + len], rax
    lea rax, [rip + ybuf]
    mov [rip + outp], rax
    lea rsi, [rip + obuf]
    call proj1
    lea rsi, [rip + xbuf]
    lea rdi, [rip + ybuf]
    xor ecx, ecx
.Ladd1:
    cmp rcx, r14
    jae .Ladd1d
    movss xmm0, [rsi + rcx*4]
    addss xmm0, [rdi + rcx*4]
    movss [rsi + rcx*4], xmm0
    inc rcx
    jmp .Ladd1
.Ladd1d:

    # LN2
    lea rax, [rip + xbuf]
    mov [rip + lnx], rax
    mov rax, [rip + g2p]
    mov [rip + lng], rax
    mov rax, [rip + b2p]
    mov [rip + lnb], rax
    lea rax, [rip + hbuf]
    mov [rip + lno], rax
    call ln

    # g = W1 h
    mov rax, [rip + d2]
    shl rax, 2
    add rax, [rip + bwoff]
    mov [rip + wbase], rax
    mov rax, [rip + dffv]
    mov [rip + rows], rax
    mov rax, r14
    mov [rip + len], rax
    lea rax, [rip + gbuf]
    mov [rip + outp], rax
    lea rsi, [rip + hbuf]
    call proj1

    # GELU(g)
    lea rdi, [rip + gbuf]
    xor ecx, ecx
.Lgelu:
    cmp rcx, [rip + dffv]
    jae .Lgelud
    movss xmm1, [rdi + rcx*4]
    mulss xmm1, [rip + m1p702]
    movaps xmm0, xmm1
    call expf_approx
    addss xmm0, [rip + one]
    movss xmm1, [rdi + rcx*4]
    divss xmm1, xmm0
    movss [rdi + rcx*4], xmm1
    inc rcx
    jmp .Lgelu
.Lgelud:

    # x += W2 g
    mov rax, [rip + d2]
    shl rax, 2
    mov rdx, [rip + dffv]
    imul rdx, r14
    add rax, rdx
    add rax, [rip + bwoff]
    mov [rip + wbase], rax
    mov rax, r14
    mov [rip + rows], rax
    mov rax, [rip + dffv]
    mov [rip + len], rax
    lea rax, [rip + ybuf]
    mov [rip + outp], rax
    lea rsi, [rip + gbuf]
    call proj1
    lea rsi, [rip + xbuf]
    lea rdi, [rip + ybuf]
    xor ecx, ecx
.Ladd2:
    cmp rcx, r14
    jae .Ladd2d
    movss xmm0, [rsi + rcx*4]
    addss xmm0, [rdi + rcx*4]
    movss [rsi + rcx*4], xmm0
    inc rcx
    jmp .Ladd2
.Ladd2d:

    inc qword ptr [rip + bcur]
    jmp .Lblk
.Lblkd:
    mov rax, [rip + tcur]
    cmp rax, [rip + plen]
    jae .Ssample
    mov rdx, [rip + promptp]
    movzx rcx, byte ptr [rdx + rax]
    jmp .Sembed
.Ssample:
    # sample from xbuf: softmax, xorshift32, inverse CDF, then xbuf = E[token]
    lea rsi, [rip + xbuf]
    movss xmm6, [rsi]
    mov ecx, 1
.Smx:
    cmp rcx, r14
    jae .Smxd
    movss xmm1, [rsi + rcx*4]
    maxss xmm6, xmm1
    inc rcx
    jmp .Smx
.Smxd:
    xorps xmm7, xmm7
    xor ecx, ecx
.Sex:
    cmp rcx, r14
    jae .Sexd
    movss xmm0, [rsi + rcx*4]
    subss xmm0, xmm6
    call expf_approx
    movss [rsi + rcx*4], xmm0
    addss xmm7, xmm0
    inc rcx
    jmp .Sex
.Sexd:
    mov eax, [rip + rng]
    mov edx, eax
    shl edx, 13
    xor eax, edx
    mov edx, eax
    shr edx, 17
    xor eax, edx
    mov edx, eax
    shl edx, 5
    xor eax, edx
    mov [rip + rng], eax
    shr eax, 8
    cvtsi2ss xmm0, eax
    mulss xmm0, [rip + inv2p24]
    mulss xmm0, xmm7
    xor ecx, ecx
    xorps xmm1, xmm1
.Swalk:
    movss xmm2, [rsi + rcx*4]
    addss xmm1, xmm2
    comiss xmm1, xmm0
    jae .Sfound
    inc rcx
    cmp rcx, r14
    jb .Swalk
    dec rcx
.Sfound:
.Sembed:
    lea rax, [rip + seq]
    mov rdx, [rip + tcur]
    mov [rax + rdx*8], rcx
    mov rax, rcx
    imul rax, r14
    shl rax, 2
    mov rdx, [rip + ep]
    add rdx, rax
    lea rdi, [rip + xbuf]
    mov rsi, rdx
    xor ecx, ecx
.Scopy:
    cmp rcx, r14
    jae .Scopyd
    mov eax, [rsi + rcx*4]
    mov [rdi + rcx*4], eax
    inc rcx
    jmp .Scopy
.Scopyd:
    inc qword ptr [rip + tcur]
    jmp .Ltok
.Ltokdone:

    # output the generated token sequence: T x 8 hex digits
    lea rdi, [rip + hexbuf]
    mov r8, [rip + plen]
.Lseq:
    cmp r8, r13
    jae .Lseqd
    lea rax, [rip + seq]
    mov rax, [rax + r8*8]
    shl rax, 56
    push r8
    mov ecx, 2
    call hex64
    pop r8
    inc r8
    jmp .Lseq
.Lseqd:    mov byte ptr [rdi], 10
    mov ecx, -11
    call GetStdHandle
    mov rcx, rax
    lea rdx, [rip + hexbuf]
    mov r8, r13
    sub r8, [rip + plen]
    shl r8, 1
    inc r8
    lea r9, [rip + written]
    mov qword ptr [rsp + 0x20], 0
    call WriteFile
    xor ecx, ecx
    call ExitProcess

# ---- ln: [lnx] x, [lng] gamma, [lnb] beta, [lno] out, d = r14 ----
ln:
    mov rsi, [rip + lnx]
    xorps xmm0, xmm0
    xor ecx, ecx
.Llsum:
    cmp rcx, r14
    jae .Llsumd
    addss xmm0, [rsi + rcx*4]
    inc rcx
    jmp .Llsum
.Llsumd:
    cvtsi2ss xmm1, r14
    divss xmm0, xmm1
    movaps xmm6, xmm0
    xorps xmm7, xmm7
    xor ecx, ecx
.Llvar:
    cmp rcx, r14
    jae .Llvrd
    movss xmm0, [rsi + rcx*4]
    subss xmm0, xmm6
    mulss xmm0, xmm0
    addss xmm7, xmm0
    inc rcx
    jmp .Llvar
.Llvrd:
    cvtsi2ss xmm1, r14
    divss xmm7, xmm1
    addss xmm7, [rip + eps]
    sqrtss xmm7, xmm7
    movss xmm1, [rip + one]
    divss xmm1, xmm7
    mov rdi, [rip + lno]
    mov r8, [rip + lng]
    mov r9, [rip + lnb]
    xor ecx, ecx
.Llout:
    cmp rcx, r14
    jae .Lloutd
    movss xmm0, [rsi + rcx*4]
    subss xmm0, xmm6
    mulss xmm0, xmm1
    mulss xmm0, [r8 + rcx*4]
    addss xmm0, [r9 + rcx*4]
    movss [rdi + rcx*4], xmm0
    inc rcx
    jmp .Llout
.Lloutd:
    ret

# ---- proj1: [rows],[len],[wbase],[outp], rsi = x ----
proj1:
    mov rdi, [rip + streambase]
    mov rcx, [rip + nescp]
    lea r9, [rbx + rcx*4]
    mov qword ptr [rip + cur], 0
    mov qword ptr [rip + row_o], 0
.Lpo:
    mov rax, [rip + row_o]
    cmp rax, [rip + rows]
    jae .Lpd
    mov rcx, [rip + len]
    imul rcx, rax
    add rcx, [rip + wbase]
    mov [rip + rowbase], rcx
    mov rcx, [rip + len]
    mov [rip + rowlen], rcx
    shr rcx, 3
    lea rcx, [rcx + rcx*2]
    shl rcx, 2
    imul rcx, rax
    mov rdx, [rip + wbase]
    lea rdx, [rdx + rdx*2]
    shr rdx, 1
    add rcx, rdx
    lea r10, [rdi + rcx]
    mov rdx, [rip + len]
    call gemv_row
    mov rax, [rip + outp]
    mov rcx, [rip + row_o]
    movss [rax + rcx*4], xmm0
    inc qword ptr [rip + row_o]
    jmp .Lpo
.Lpd:
    ret

# ---- gemv_row: r10 row stream, rsi x, rdx len ----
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
    cmp r11, [rip + nescp]
    jae .gred
    mov edx, [rbx + r11*4]
    mov rax, [rip + rowbase]
    cmp rdx, rax
    jae .ge_in
    inc r11
    mov [rip + cur], r11
    jmp .gre
.ge_in:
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
fname:      .asciz "tblock.bin"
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
inv2p24:    .float 5.960464477539063e-08
eps:        .float 1e-5
m1p702:     .float -1.702
hexbuf:     .space 512

.section .bss
.align 32
tmp8:    .space 32
xbuf:    .space 2048
hbuf:    .space 2048
qbuf:    .space 2048
obuf:    .space 2048
ybuf:    .space 2048
gbuf:    .space 4096
sbuf:    .space 4096
kcache:  .space 32768
vcache:  .space 32768
nb:      .quad 0
blockw:  .quad 0
bwoff:   .quad 0
lnbase:  .quad 0
plen:    .quad 0
promptp: .quad 0
bcur:    .quad 0
kbase:   .quad 0
vbase:  .quad 0
d2:      .quad 0
dffv:    .quad 0
nescp:   .quad 0
hd:      .quad 0
invsqrt: .quad 0
rows:    .quad 0
len:     .quad 0
wbase:   .quad 0
outp:    .quad 0
row_o:   .quad 0
rowbase: .quad 0
rowlen:  .quad 0
cur:     .quad 0
tcur:    .quad 0
cnt:     .quad 0
hh:      .quad 0
jj:      .quad 0
uu:      .quad 0
x0p:     .quad 0
g1p:     .quad 0
b1p:     .quad 0
g2p:     .quad 0
b2p:     .quad 0
lnx:     .quad 0
lng:     .quad 0
lnb:     .quad 0
lno:     .quad 0
streambase: .quad 0
amax:    .quad 0
rng:     .long 0
ep:      .quad 0
seq:     .space 2048
written: .quad 0
nread:   .quad 0
