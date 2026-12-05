# xeno_attn.s - multi-head attention in pure x86-64 assembly (GAS, Intel).
# Q=X Wq^T, K=X Wk^T, V=X Wv^T ; per head: softmax(Q K^T/sqrt(hd)) V ; out = X + (O Wo^T)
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

# projection: out[i*d+o] = dot(W[midx] row o, in[i*d], d)
.macro PROJ midx, outb, inb
    mov rdi, [rip + streambase]
    mov rcx, [rip + nescp]
    lea r9, [rbx + rcx*4]
    mov qword ptr [rip + row_o], 0
.Lpo\@:
    mov rax, [rip + row_o]
    cmp rax, r14
    jae .Lpd\@
    mov rcx, rax
    imul rcx, r14
    mov rdx, r14
    imul rdx, r14
    imul rdx, \midx
    add rcx, rdx
    mov [rip + rowbase], rcx
    mov [rip + rowlen], r14
    mov qword ptr [rip + tok], 0
.Lpt\@:
    mov rax, [rip + tok]
    cmp rax, r13
    jae .Lptd\@
    mov rcx, r14
    shr rcx, 3
    lea rcx, [rcx + rcx*2]
    shl rcx, 2
    imul rcx, [rip + row_o]
    mov rdx, [rip + mbytes]
    imul rdx, \midx
    add rcx, rdx
    mov rdi, [rip + streambase]
    lea r10, [rdi + rcx]
    lea rsi, [rip + \inb]
    mov rcx, rax
    imul rcx, r14
    lea rsi, [rsi + rcx*4]
    mov rdx, r14
    call gemv_row
    lea rdx, [rip + \outb]
    mov rax, [rip + tok]
    imul rax, r14
    add rax, [rip + row_o]
    movss [rdx + rax*4], xmm0
    inc qword ptr [rip + tok]
    jmp .Lpt\@
.Lptd\@:
    inc qword ptr [rip + row_o]
    jmp .Lpo\@
.Lpd\@:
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

    # bundle: S(0) d(8) H(16) nesc(24) lut(32) stream(48) X esc_idx esc_e
    mov r13, [r12]
    mov r14, [r12 + 8]
    mov r15, [r12 + 16]
    mov rax, [r12 + 24]
    mov [rip + nescp], rax
    lea rax, [r12 + 32]
    lea rdi, [r12 + 48]
    mov [rip + streambase], rdi
    mov rcx, r14
    imul rcx, r14
    shl rcx, 2              # 4*d*d
    shr rcx, 3
    lea rcx, [rcx + rcx*2]
    shl rcx, 2              # stream bytes
    mov [rip + mbytes], rcx
    shr qword ptr [rip + mbytes], 2   # per-matrix bytes
    lea rsi, [rdi + rcx]
    mov [rip + xbase], rsi
    mov rcx, r13
    imul rcx, r14
    shl rcx, 2
    lea rbx, [rsi + rcx]     # esc_idx
    mov rcx, [rip + nescp]
    lea r9, [rbx + rcx*4]    # esc_e

    vmovdqu xmm12, [rax]
    vinserti128 ymm12, ymm12, xmm12, 1
    vpbroadcastd ymm13, [rip + c_hi_bytes]
    vpbroadcastd ymm14, [rip + c_m80]
    vpbroadcastd ymm15, [rip + c_m7f]
    vmovdqu xmm5, [rip + c_nib]
    mov qword ptr [rip + cur], 0

    # copy X into .bss xbuf
    mov rsi, [rip + xbase]
    lea rdi, [rip + xbuf]
    mov rcx, r13
    imul rcx, r14
    shl rcx, 2
    rep movsb

    PROJ 0, qbuf, xbuf
    PROJ 1, kbuf, xbuf
    PROJ 2, vbuf, xbuf

    # hd = d/H ; invsqrt = 1/sqrt(hd)
    mov rax, r14
    xor edx, edx
    div r15
    mov [rip + hd], rax
    cvtsi2ss xmm0, rax
    sqrtss xmm0, xmm0
    movss xmm1, [rip + one]
    divss xmm1, xmm0
    movss [rip + invsqrt], xmm1

    # attention
    mov qword ptr [rip + hh], 0
.Lh:
    mov rax, [rip + hh]
    cmp rax, r15
    jae .Latt_done
    mov qword ptr [rip + ii], 0
.Li:
    mov rax, [rip + ii]
    cmp rax, r13
    jae .Li_done
    mov qword ptr [rip + jj], 0
.Lj:
    mov rax, [rip + jj]
    cmp rax, r13
    jae .Lj_done
    xorps xmm2, xmm2
    mov qword ptr [rip + tt], 0
.Lt:
    mov rax, [rip + tt]
    cmp rax, [rip + hd]
    jae .Lt_done
    mov rcx, [rip + ii]
    imul rcx, r14
    mov rdx, [rip + hh]
    imul rdx, [rip + hd]
    add rcx, rdx
    add rcx, rax
    lea rsi, [rip + qbuf]
    movss xmm3, [rsi + rcx*4]
    mov rcx, [rip + jj]
    imul rcx, r14
    add rcx, rdx
    add rcx, rax
    lea rdi, [rip + kbuf]
    mulss xmm3, [rdi + rcx*4]
    addss xmm2, xmm3
    inc qword ptr [rip + tt]
    jmp .Lt
.Lt_done:
    mulss xmm2, [rip + invsqrt]
    lea rdi, [rip + sbuf]
    mov rax, [rip + jj]
    movss [rdi + rax*4], xmm2
    inc qword ptr [rip + jj]
    jmp .Lj
.Lj_done:
    # softmax over S
    lea rsi, [rip + sbuf]
    movss xmm6, [rsi]
    mov ecx, 1
.Lmx:
    cmp rcx, r13
    jae .Lmxd
    movss xmm1, [rsi + rcx*4]
    maxss xmm6, xmm1
    inc rcx
    jmp .Lmx
.Lmxd:
    xorps xmm7, xmm7
    xor ecx, ecx
.Lex:
    cmp rcx, r13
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
    cmp rcx, r13
    jae .Lnmd
    movss xmm0, [rsi + rcx*4]
    divss xmm0, xmm7
    movss [rsi + rcx*4], xmm0
    inc rcx
    jmp .Lnm
.Lnmd:
    # O[i][h*hd+t] = sum_j p[j] V[j][h*hd+t]
    mov qword ptr [rip + tt], 0
.Lot:
    mov rax, [rip + tt]
    cmp rax, [rip + hd]
    jae .Lot_done
    xorps xmm2, xmm2
    mov qword ptr [rip + jj], 0
.Loj:
    mov rcx, [rip + jj]
    cmp rcx, r13
    jae .Loj_done
    lea rdi, [rip + sbuf]
    movss xmm3, [rdi + rcx*4]
    mov rdx, rcx
    imul rdx, r14
    mov rcx, [rip + hh]
    imul rcx, [rip + hd]
    add rdx, rcx
    add rdx, rax
    lea rdi, [rip + vbuf]
    mulss xmm3, [rdi + rdx*4]
    addss xmm2, xmm3
    inc qword ptr [rip + jj]
    jmp .Loj
.Loj_done:
    mov rcx, [rip + ii]
    imul rcx, r14
    mov rdx, [rip + hh]
    imul rdx, [rip + hd]
    add rcx, rdx
    add rcx, rax
    lea rdi, [rip + obuf]
    movss [rdi + rcx*4], xmm2
    inc qword ptr [rip + tt]
    jmp .Lot
.Lot_done:
    inc qword ptr [rip + ii]
    jmp .Li
.Li_done:
    inc qword ptr [rip + hh]
    jmp .Lh
.Latt_done:

    PROJ 3, ybuf, obuf

    # out = X + Y, stats
    mov rsi, [rip + xbase]
    lea rdi, [rip + ybuf]
    xorps xmm0, xmm0
    movss xmm1, [rdi]
    addss xmm1, [rsi]
    movaps xmm2, xmm1
    xor edx, edx
    mov rcx, r13
    imul rcx, r14           # count = S*d
    xor r8d, r8d
.Lout:
    cmp r8, rcx
    jae .Loutd
    movss xmm3, [rsi + r8*4]
    addss xmm3, [rdi + r8*4]
    addss xmm0, xmm3
    comiss xmm3, xmm1
    jae .Lnomn
    movaps xmm1, xmm3
.Lnomn:
    comiss xmm3, xmm2
    jbe .Lnomx
    movaps xmm2, xmm3
    mov edx, r8d
.Lnomx:
    inc r8
    jmp .Lout
.Loutd:
    movaps xmm4, xmm1
    movaps xmm5, xmm2
    mov [rip + amax], edx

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

# r10 = row stream, rsi = vector, rdx = len ; rowbase/rowlen/cur from .bss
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
fname:      .asciz "attn.bin"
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
hexbuf:     .space 48

.section .bss
.align 32
tmp8:    .space 32
xbuf:    .space 4096
qbuf:    .space 4096
kbuf:    .space 4096
vbuf:    .space 4096
obuf:    .space 4096
ybuf:    .space 4096
sbuf:    .space 4096
hd:      .quad 0
invsqrt: .quad 0
mbytes:  .quad 0
nescp:   .quad 0
row_o:   .quad 0
tok:     .quad 0
hh:      .quad 0
ii:      .quad 0
jj:      .quad 0
tt:      .quad 0
rowbase: .quad 0
rowlen:  .quad 0
cur:     .quad 0
xbase:   .quad 0
streambase: .quad 0
amax:    .quad 0
written: .quad 0
nread:   .quad 0
