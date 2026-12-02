`include "fixed_params.vh"

// Part 4 (INT8 build): one pre-norm encoder block whose matrix products all run on ONE shared
// multiplier pool.
//   x   = x + Attention(LayerNorm1(x))
//   out = x + FC2(GELU(FC1(LayerNorm2(x))))
//
// Why it is faster. In transformer_block_head_serial.sv every multiplier array belongs to one
// step: the FC1 units work only in FC1, the attention units only in H2 and H6, and so on, so
// in any cycle most of the block's multipliers are idle. Here the same multipliers form one
// pool and every matrix product of the block is mapped onto it, so each step can use nearly
// all of them. The arithmetic of every value is unchanged (same operands, same integer sums,
// same rounding), so python/vit_fixed.py still models this block exactly.
//
// Resources per block (the handout's rule: an 8-bit multiplier counts as 1/4 of a 16-bit one)
//   provided INT8 block   linear units 4 x (Q 16x64 + K 16x64 + V 16x64 + FC1 128x64 +
//                         FC2 64x128) = 77824 8x8 = 19456 16x16 equivalents, plus the H2 unit
//                         (50 x 16) and the H6 unit (16 x 50), 1600 16x16: 21056 in total
//   this block            NROW = 1316 rows x 16 groups x 4 = 84224 signed 8x8 multipliers
//                         = 77824 + 6400, the 1600 16x16 multipliers of H2 and H6 counted as
//                         6400 8x8 (the handout's rule). The pool has only signed 8x8
//                         multipliers. A 16-bit product uses the four of one group through
//                         an exact offset digit split (a - 128 = 256 ah + al, ah and al signed
//                         8-bit; then a*b = 65536 ah bh + 256 (ah bl + al bh) + al bl
//                         + 128 (a - 128) + 128 (b - 128) + 16384), so the extra cost is a
//                         few adders and shifts per group, no multiplier.
//   INT8 input quantizers (x * x_mult, 16-bit x) and output rescalers (acc * y_mult, acc of
//   21 bits for 64-term sums, 22 bits for 128-term sums), counted as area x_bits * 31:
//   provided INT8 block   4 x 384 = 1536 quantizers (16 bit), 4 x 176 = 704 rescalers (21 bit)
//                         and 4 x 64 = 256 rescalers (22 bit): 44992 x 31
//   this block            NX = 1088 quantizers (16 bit), 640 rescalers (22 bit, slots 0 .. 639,
//                         the only ones that ever take a 128-term sum) and 640 (21 bit):
//                         44928 x 31
//   Everything else is as in the provided block: one LayerNorm unit each for LN1 and LN2,
//   one softmax unit (H3 .. H5, one head at a time), the GELU table, the residual adders.
//   No cycle does more work along any path than a cycle of the provided block: a cycle is one
//   element-wise step, or one pass through the pool with its quantizers and rescalers (the
//   provided linear unit also quantizes, multiplies and rescales in one cycle), or both side
//   by side on different data.
//
// Pool jobs (tokens or query rows per cycle, pool rows used)
//   QKV    Q, K, V of one head, first kept head    TQ = 17 tokens, 816 rows (8-bit),
//          quantizers 17 x 64 = 1088, rescalers 816; the quantized LayerNorm output is kept
//          in xq1_r for the other heads                                           3 cycles
//   QKV    the same for a later head               TQ2 = 26 tokens, 1248 rows, no
//          quantizers (reads xq1_r), rescalers 1248                               2 cycles
//   SCORE  S = Q K^T / 4                           TS = 26 query rows, 1300 rows (16-bit);
//          one row = one score (16-term dot)                                      2 cycles
//   PV     context = P V                           TP = 26 query rows, 1300 rows (16-bit);
//          one output = 3 rows (terms 0 .. 47) plus 2 terms (48, 49) of a shared tail row,
//          whose pairs of groups are summed separately                            2 cycles
//   FC1    64 -> 128                               T1 = 10 tokens, 1280 rows (8-bit),
//          quantizers 640, rescalers 1280                                         5 cycles
//   FC2    128 -> 64                               T2 = 10 tokens, 1280 rows (8-bit),
//          no quantizers (see GELU below), rescalers 640                          5 cycles
//   With a narrow MLP (mlp_width = 64, see below):
//   FC1    64 -> 64                                T1N = 17 tokens, 1088 rows,
//          quantizers 1088, rescalers 1088                                        3 cycles
//   FC2    64 -> 64                                T2N = 20 tokens, 1280 rows (one row per
//          output), rescalers 1280                                                3 cycles
//   GELU   one table lookup per element, as in the provided block, but the table holds GELU
//          followed by the FC2 input quantizer (int8), written per block by the export from
//          x_mult of FC2. GELU-then-quantize and the table give identical values, so FC2
//          needs no quantizers. The table has 64K int8 entries per block; the provided
//          GELU table has 64K 16-bit entries.
//
// Schedule of one image (K kept heads):
//   IDLE   accept the image and compute LayerNorm1 of it in the same cycle (the provided
//          block only copies the image in this cycle and computes LN1 in the next one).
//          The arriving image is the previous block's y_r, which it holds in its DONE cycle,
//          so this LayerNorm runs in a cycle the latency already counts. Block 0 receives
//          the image from outside: it registers it first and computes LN1 in the next cycle
//          (state LN0), as the provided block does, so nothing is computed before the accept.
//   H1W 3  QKV of the first kept head
//   per kept head h:
//     H2 2   scores of h (1 cycle when the first half was computed ahead, see H5)
//     H3, H4, H5 (the softmax unit); meanwhile the pool is free and computes Q, K and V of
//            the next kept head in H3 and H4, and the first 26 score rows of the next head
//            in H5 (S of h is no longer needed after H3). V is double-buffered because H6
//            still needs the V of h.
//     H6 2   context of h
//   RES1 1, LN2 1, FC1 5, GELU 1, FC2 5, RES2 1, DONE 1
// Occupancy: 20 + 6 K cycles (K > 0); 14 cycles with every head of the block pruned (the
// block then computes LayerNorm2 in the accept cycle and skips LN1, RES1 and LN2).
//
// MLP pruning (Part 4): when FC1 rows 64 .. 127 of a block are dead (int8 weights and bias all
// zero), their FC1 outputs are exactly 0, GELU-and-quantize maps 0 to 0, and they add nothing
// to FC2. export_rtl_data.py then writes mlp_width = 64 for the block and the block skips
// those 64 hidden channels in FC1 and FC2 (3 + 3 cycles instead of 5 + 5). The result is
// identical to computing them, so the golden model needs no change.
// Occupancy with mlp_width = 64: 16 + 6 K cycles (K > 0), 10 cycles with every head pruned.
// MLP removal: when every hidden channel is dead and the FC2 bias is zero, the MLP adds exactly
// zero; export_rtl_data.py writes mlp_width = 0 and the block ends after RES1 (LN2 .. RES2
// skipped): occupancy 7 + 6 K (K > 0), and 2 for a block with no head and no MLP, which
// passes the image on unchanged.
//
// CLS-only tail (Part 4): the classifier reads only token 0 (CLS), and LayerNorm, the MLP and
// the residual adds work on each token separately. So once no later block has a kept head,
// rows 1 .. 49 can no longer reach the logits. Such blocks (cls_only, from the head mask that
// travels with the image, see below) 
// compute the attention output of query row 0 only (Q, K and V are still computed for every
// token, the softmax unit still works on the whole matrix) and the MLP of token 0 only. Rows
// 1 .. 49 of their output are left as residual 1 of the attention rows that were not computed
// (context 0), i.e. the block input; python/vit_fixed.py models exactly this (cls_tail).
// Per cls_only block: SCORE and PV take 1 cycle per head (H2 of a later head is done ahead in
// H5), FC1 and FC2 1 cycle each.
//
// Head pruning works as in the provided block: only the kept heads are visited, a pruned
// head costs no cycles and its 16 context channels stay zero. The head mask travels with the
// image: block 0 samples all six rows when it accepts the image, every block passes them on
// with the image (in_masks, out_masks), and each block uses its own row. So every image is
// computed with one mask, even if head_mask changes while images are in flight, and the
// cls_only decision of a block always agrees with the later blocks.
//
// Q, K and V read the same LayerNorm output, so they share one input quantizer: x_mult of
// Q, K and V must be equal (quantize_ptq.py calibrates them on the same tensor, so they are).
// The block stops the simulation if they differ.
module transformer_block_pooled #(
    parameter int BLOCK_IDX = 0          // position in the chain; block 0 takes the image from outside
) (
    input  logic clk,
    input  logic rst,

    input  logic                         in_valid,
    output logic                         in_ready,
    input  logic [15:0]                  in_image_id,
    input  logic signed [`MAT_T_D_W-1:0] x_flat,

    input  signed [`VEC_D_W-1:0]   n1w_flat,
    input  signed [`VEC_D_W-1:0]   n1b_flat,
    input  signed [`W_D_D_W-1:0]   wq_flat,
    input  signed [`VEC_D_W-1:0]   bq_flat,
    input  signed [`W_D_D_W-1:0]   wk_flat,
    input  signed [`VEC_D_W-1:0]   bk_flat,
    input  signed [`W_D_D_W-1:0]   wv_flat,
    input  signed [`VEC_D_W-1:0]   bv_flat,
    input  signed [`VEC_D_W-1:0]   n2w_flat,
    input  signed [`VEC_D_W-1:0]   n2b_flat,
    input  signed [`W_DFF_D_W-1:0] fc1_w_flat,
    input  signed [`VEC_DFF_W-1:0] fc1_b_flat,
    input  signed [`W_D_DFF_W-1:0] fc2_w_flat,
    input  signed [`VEC_D_W-1:0]   fc2_b_flat,

    input  signed [`W8_D_D_W-1:0]   wq8_flat,
    input  signed [`W8_D_D_W-1:0]   wk8_flat,
    input  signed [`W8_D_D_W-1:0]   wv8_flat,
    input  signed [`W8_DFF_D_W-1:0] fc1_w8_flat,
    input  signed [`W8_D_DFF_W-1:0] fc2_w8_flat,
    input  logic [31:0]             xm_q, xm_k, xm_v, xm_fc1, xm_fc2,
    input  logic [`MULT_D_W-1:0]    ym_q_flat, ym_k_flat, ym_v_flat, ym_fc2_flat,
    input  logic [`MULT_DFF_W-1:0]  ym_fc1_flat,
    input  logic signed [7:0]       gelu_q8 [65536],   // GELU then FC2 quantizer, see the header
    input  logic [7:0]              mlp_width,         // 0, 64 or 128 live hidden channels

    input  logic [`BLOCKS*`HEADS-1:0] in_masks,        // head mask of the image, row b at [b*4 +: 4]
    output logic [`BLOCKS*`HEADS-1:0] out_masks,

    output logic                         out_valid,
    input  logic                         out_ready,
    output logic [15:0]                  out_image_id,
    output logic signed [`MAT_T_D_W-1:0] y_flat,

    output logic                         busy
);

    localparam int HS_W   = `T * `T * `SCORE_WIDTH;
    localparam int HA_W   = `T * `T * `WIDTH;
    localparam int HSUM_W = `T * 32;
    localparam int HIDX_W = $clog2(`HEADS + 1);
    localparam int HD     = `HEAD_DIM;

    // Shared resources (see the header).
    localparam int NROW = 1316;   // pool rows
    localparam int NG   = 16;     // multiplier groups per row
    localparam int NX   = 1088;   // input quantizers (16-bit input)
    localparam int NY   = 1280;   // output rescalers: slots 0 .. 639 22-bit, 640 .. 1279 21-bit
    localparam bit FIRST = (BLOCK_IDX == 0);
    // Tokens or query rows per cycle of each pool job.
    localparam int TQ  = 17;      // QKV of the first kept head
    localparam int TQ2 = 26;      // QKV of a later head
    localparam int TS  = 26;
    localparam int TP  = 26;
    localparam int T1  = 10;
    localparam int T2  = 10;
    localparam int T1N = 17;      // FC1 and FC2 with mlp_width = 64
    localparam int T2N = 20;
    localparam int HN  = 64;
    localparam int PV_TAIL = TP * HD * 3;   // first tail row of the PV job

    `include "fixed_math.vh"
    `include "exp_lut.vh"

    // Every job must fit in the pool, the quantizers and the rescalers, and the overlapped
    // jobs must fit in the softmax cycles (QKV of a later head in H3 and H4, 26 score rows
    // in H5).
    initial begin
        if (TQ * 3 * HD > NROW || TQ * `D > NX || TQ * 3 * HD > NY) $fatal(1, "QKV job does not fit");
        if (TQ2 * 3 * HD > NROW || TQ2 * 3 * HD > NY || TQ2 * 2 < `T) $fatal(1, "QKV2 job does not fit");
        if (TS * `T > NROW || TS * 2 < `T) $fatal(1, "SCORE job does not fit");
        if (PV_TAIL + TP * 2 > NROW || `T != 3 * NG + 2) $fatal(1, "PV job does not fit");
        if (T1 * `DFF > NROW || T1 * `D > NX || T1 * `DFF > NY) $fatal(1, "FC1 job does not fit");
        if (T2 * `D * 2 > NROW || T2 * `D > NY) $fatal(1, "FC2 job does not fit");
        if (T1N * HN > NROW || T1N * `D > NX || T1N * HN > NY) $fatal(1, "narrow FC1 job does not fit");
        if (T2N * `D > NROW || T2N * `D > NY || HN != `D) $fatal(1, "narrow FC2 job does not fit");
        if (NROW * NG * 4 != 77824 + 6400) $fatal(1, "multiplier budget changed");
        if (NX * 16 + 640 * 22 + (NY - 640) * 21 > 1536 * 16 + 704 * 21 + 256 * 22 || T2 * `D > 640)
            $fatal(1, "quantizer and rescaler budget exceeded");
    end

    typedef enum logic [3:0] {
        S_IDLE, S_LN0, S_H1W,
        S_H2, S_H3, S_H4, S_H5, S_H6,
        S_RES1, S_LN2, S_FC1, S_GELU, S_FC2, S_RES2, S_DONE
    } state_t;

    typedef enum logic [2:0] {J_NONE, J_QKV, J_SCORE, J_PV, J_FC1, J_FC2} job_t;

    function automatic logic [HIDX_W-1:0] next_kept_head(input logic [`HEADS-1:0] mask,
                                                         input int first);
        next_kept_head = HIDX_W'(`HEADS);
        for (int h = `HEADS - 1; h >= first; h = h - 1)
            if (mask[h])
                next_kept_head = HIDX_W'(h);
    endfunction

    // Q4.12 -> int8 with the layer's x_mult (one input quantizer).
    function automatic logic signed [7:0] quant8(input logic signed [15:0] x, input logic [31:0] m);
        logic signed [63:0] xv, mv, t;
        xv = x;
        mv = $signed({32'd0, m});
        t = (xv * mv + (64'sd1 <<< (`QSHIFT - 1))) >>> `QSHIFT;
        if (t > 64'sd127)
            t = 64'sd127;
        else if (t < -64'sd127)
            t = -64'sd127;
        quant8 = t[7:0];
    endfunction

    // int32 sum -> Q4.12 with y_mult and the Q4.12 bias (one output rescaler).
    function automatic logic signed [15:0] rescale16(input logic signed [63:0] acc,
                                                     input logic [31:0] m,
                                                     input logic signed [15:0] b);
        logic signed [63:0] mv, bv, y;
        mv = $signed({32'd0, m});
        bv = b;
        y = ((acc * mv + (64'sd1 <<< (`QSHIFT - 1))) >>> `QSHIFT) + bv;
        rescale16 = sat16(y);
    endfunction

    state_t state;
    job_t   job;
    logic [6:0] tok;                    // first token / query row of the current cycle
    logic [6:0] score_tok;              // first score row of h_cur still to compute
    logic [6:0] sc_base;                // first score row of this cycle's SCORE job
    logic [HIDX_W-1:0] h_cur;           // head in H2 .. H6
    logic [HIDX_W-1:0] next_head;
    logic [HIDX_W-1:0] in_first_head;   // first kept head of the arriving image
    logic              in_cls;          // no later block keeps a head, for the arriving image
    logic [`HEADS-1:0] mask_r;
    logic [`BLOCKS*`HEADS-1:0] masks_r; // whole head mask of the image in the block
    // Start of the computation: in the accept cycle (blocks 1 .. 5), or in LN0 (block 0).
    logic              st_go;
    logic signed [`MAT_T_D_W-1:0] st_x;
    logic [HIDX_W-1:0] st_first_head;
    logic [15:0] image_id_r;

    // QKV job: H1W for the first kept head, H3 and H4 for the next kept head.
    logic              qkv_run;
    logic              qkv_first;       // first head: quantize, and keep the result in xq1_r
    logic [6:0]        qkv_tok;
    logic [HIDX_W-1:0] qkv_head;
    logic              qkv_vb;          // V buffer the QKV job writes
    logic              vb;              // V buffer of h_cur
    logic [6:0]        qkv_n;           // tokens per cycle of the QKV job
    logic              cls_r;           // cls_only of the image in the block
    logic [6:0]        nq;              // rows needed: 1 (cls_only) or 50
    logic [HIDX_W-1:0] next2_head;      // kept head after next_head
    logic              narrow;          // mlp_width = 64
    logic [6:0]        n1, n2;          // tokens per cycle of FC1 and FC2
    logic [7:0]        w1;              // FC1 outputs per token

    logic signed [`MAT_T_D_W-1:0] x_r;
    logic signed [`MAT_T_D_W-1:0] norm1_r;
    logic signed [7:0]            xq1_r [`T][`D];     // quantized LayerNorm1 output
    logic signed [15:0]           q16_r [`T][HD];     // Q4.12 (INT8 projections are 16-bit)
    logic signed [15:0]           k16_r [`T][HD];
    logic signed [15:0]           v16_r [2][`T][HD];
    logic signed [HS_W-1:0]       score_h_r;
    logic signed [HA_W-1:0]       centered_h_r;
    logic signed [HA_W-1:0]       exp_h_r;
    logic [HSUM_W-1:0]            sum_exp_h_r;
    logic signed [HA_W-1:0]       prob_h_r;
    logic signed [`MAT_T_D_W-1:0] ctx_r;
    logic signed [`MAT_T_D_W-1:0] att_out_r;
    logic signed [`MAT_T_D_W-1:0] norm2_r;
    logic signed [`MAT_T_DFF_W-1:0] fc1_r;
    logic signed [7:0]            gelu8_r [`T][`DFF];  // int8 FC2 input
    logic signed [`MAT_T_D_W-1:0] fc2_r;
    logic signed [`MAT_T_D_W-1:0] y_r;

    logic signed [`MAT_T_D_W-1:0] norm1_comb;
    logic signed [HA_W-1:0]       centered_h_comb;
    logic signed [HA_W-1:0]       exp_h_comb;
    logic [HSUM_W-1:0]            sum_exp_h_comb;
    logic signed [HA_W-1:0]       prob_h_comb;
    logic signed [`MAT_T_D_W-1:0] att_out_comb;
    logic signed [`MAT_T_D_W-1:0] norm2_comb;
    logic signed [`MAT_T_D_W-1:0] y_comb;

    assign in_first_head = next_kept_head(in_masks[BLOCK_IDX*`HEADS +: `HEADS], 0);
    assign in_cls        = ((in_masks >> ((BLOCK_IDX + 1)*`HEADS)) == '0);
    assign st_go         = FIRST ? (state == S_LN0) : (state == S_IDLE && in_valid);
    assign st_x          = FIRST ? x_r : x_flat;
    assign st_first_head = FIRST ? next_kept_head(mask_r, 0) : in_first_head;
    assign out_masks     = masks_r;
    assign next_head     = next_kept_head(mask_r, int'(h_cur) + 1);
    assign qkv_n         = qkv_first ? 7'(TQ) : 7'(TQ2);
    assign nq            = cls_r ? 7'd1 : 7'(`T);
    assign next2_head    = next_kept_head(mask_r, int'(next_head) + 1);
    assign narrow        = (mlp_width == 8'(HN));
    assign n1            = narrow ? 7'(T1N) : 7'(T1);
    assign n2            = narrow ? 7'(T2N) : 7'(T2);
    assign w1            = narrow ? 8'(HN) : 8'(`DFF);

    assign in_ready     = (state == S_IDLE);
    assign out_valid    = (state == S_DONE);
    assign out_image_id = image_id_r;
    assign y_flat       = y_r;
    assign busy         = (state != S_IDLE);

    always_comb begin
        sc_base = score_tok;
        case (state)
            S_H1W, S_H3, S_H4: job = qkv_run ? J_QKV : J_NONE;
            S_H2:  job = J_SCORE;
            // First score rows of the next head, once its Q and K are complete.
            S_H5: begin
                sc_base = '0;
                job = (next_head < `HEADS && !qkv_run) ? J_SCORE : J_NONE;
            end
            S_H6:  job = J_PV;
            S_FC1: job = J_FC1;
            S_FC2: job = J_FC2;
            default: job = J_NONE;
        endcase
    end

    // ------------------------------------------------------------------ shared datapath
    // Pool: row r, group g. In 8-bit mode the four bytes of pool_a and pool_b are four int8
    // operand pairs; in 16-bit mode the low half-words are one signed 16-bit pair.
    logic               pool_m16;
    logic [31:0]        pool_a    [NROW][NG];
    logic [31:0]        pool_b    [NROW][NG];
    logic signed [63:0] pool_dot  [NROW];       // sum of the 16 groups of a row
    logic signed [63:0] pool_pair [NROW][NG/2]; // sum of groups 2i and 2i+1
    // Input quantizers and output rescalers.
    logic signed [15:0] xq_in  [NX];
    logic [31:0]        xq_m   [NX];
    logic signed [7:0]  xq_out [NX];
    logic signed [63:0] ys_acc [NY];
    logic [31:0]        ys_m   [NY];
    logic signed [15:0] ys_b   [NY];
    logic signed [15:0] ys_out [NY];
    // Results of the current job, stored by the state machine.
    logic signed [15:0] qkv_res   [TQ2][3][HD];
    logic signed [31:0] score_res [TS][`T];
    logic signed [15:0] ctx_res   [TP][HD];
    logic signed [15:0] fc1_res   [T1N][`DFF];
    logic signed [15:0] fc2_res   [T2N][`D];

    always_comb begin : datapath
        int tk, r, i, ch, t, d;
        logic signed [63:0] p, s, a64, b64, ah, al, bh, bl;
        logic [7:0] xb [4];

        pool_m16 = (job == J_SCORE) || (job == J_PV);
        for (r = 0; r < NROW; r = r + 1)
            for (int g = 0; g < NG; g = g + 1) begin
                pool_a[r][g] = '0;
                pool_b[r][g] = '0;
            end
        for (i = 0; i < NX; i = i + 1) begin
            xq_in[i] = '0;
            xq_m[i] = '0;
        end
        for (i = 0; i < NY; i = i + 1) begin
            ys_acc[i] = '0;
            ys_m[i] = '0;
            ys_b[i] = '0;
        end

        // 1. Input quantizers: slot u * IN_DIM + d holds element d of token tok + u.
        case (job)
            J_QKV:
                if (qkv_first)
                    for (int u = 0; u < TQ; u = u + 1)
                        for (d = 0; d < `D; d = d + 1) begin
                            tk = int'(qkv_tok) + u;
                            xq_in[u*`D + d] = (tk < `T) ? $signed(`ELEM(norm1_r, tk*`D + d)) : 16'sd0;
                            xq_m[u*`D + d] = xm_q;
                        end
            J_FC1:
                for (int u = 0; u < T1N; u = u + 1)
                    for (d = 0; d < `D; d = d + 1) if (u < int'(n1)) begin
                        tk = int'(tok) + u;
                        xq_in[u*`D + d] = (tk < `T) ? $signed(`ELEM(norm2_r, tk*`D + d)) : 16'sd0;
                        xq_m[u*`D + d] = xm_fc1;
                    end
            default: ;
        endcase
        for (i = 0; i < NX; i = i + 1)
            xq_out[i] = quant8(xq_in[i], xq_m[i]);

        // 2. Pool operands.
        case (job)
            // Row (u*3 + mat)*16 + c: channel c of head qkv_head of Q (mat 0), K (1) or V (2)
            // for token qkv_tok + u; group g covers input channels 4g .. 4g+3. The int8 input
            // comes from the quantizers (first head) or from xq1_r (later heads).
            J_QKV:
                for (int u = 0; u < TQ2; u = u + 1)
                    if (u < int'(qkv_n))
                        for (int mat = 0; mat < 3; mat = mat + 1)
                            for (int c = 0; c < HD; c = c + 1) begin
                                r = (u*3 + mat)*HD + c;
                                ch = int'(qkv_head)*HD + c;
                                tk = int'(qkv_tok) + u;
                                for (int g = 0; g < NG; g = g + 1) begin
                                    for (int k = 0; k < 4; k = k + 1)
                                        if (qkv_first)
                                            xb[k] = xq_out[u*`D + 4*g + k];
                                        else
                                            xb[k] = (tk < `T) ? xq1_r[tk][4*g + k] : 8'd0;
                                    pool_a[r][g] = {xb[3], xb[2], xb[1], xb[0]};
                                    case (mat)
                                        0: pool_b[r][g] = wq8_flat[(ch*`D + 4*g)*8 +: 32];
                                        1: pool_b[r][g] = wk8_flat[(ch*`D + 4*g)*8 +: 32];
                                        default: pool_b[r][g] = wv8_flat[(ch*`D + 4*g)*8 +: 32];
                                    endcase
                                end
                            end
            // Row u*50 + j: score of query row sc_base + u and key j; group c = channel c.
            J_SCORE:
                for (int u = 0; u < TS; u = u + 1)
                    for (int j = 0; j < `T; j = j + 1) begin
                        r = u*`T + j;
                        tk = int'(sc_base) + u;
                        for (int c = 0; c < HD; c = c + 1) begin
                            pool_a[r][c] = {16'd0, (tk < `T) ? q16_r[tk][c] : 16'sd0};
                            pool_b[r][c] = {16'd0, k16_r[j][c]};
                        end
                    end
            // Context channel c of query row tok + u: rows (u*16 + c)*3 + part hold the terms
            // t = 16*part .. 16*part+15; terms 48 and 49 are groups 2(c%8) and 2(c%8)+1 of
            // tail row PV_TAIL + 2u + c/8.
            J_PV:
                for (int u = 0; u < TP; u = u + 1) begin
                    tk = int'(tok) + u;
                    for (int c = 0; c < HD; c = c + 1) begin
                        for (int part = 0; part < 3; part = part + 1) begin
                            r = (u*HD + c)*3 + part;
                            for (int g = 0; g < NG; g = g + 1) begin
                                t = part*NG + g;
                                pool_a[r][g] = {16'd0, (tk < `T) ? $signed(`ELEM(prob_h_r, tk*`T + t)) : 16'sd0};
                                pool_b[r][g] = {16'd0, v16_r[vb][t][c]};
                            end
                        end
                        r = PV_TAIL + u*2 + c/8;
                        for (int e = 0; e < 2; e = e + 1) begin
                            t = 3*NG + e;
                            pool_a[r][2*(c%8) + e] = {16'd0, (tk < `T) ? $signed(`ELEM(prob_h_r, tk*`T + t)) : 16'sd0};
                            pool_b[r][2*(c%8) + e] = {16'd0, v16_r[vb][t][c]};
                        end
                    end
                end
            // Row u*W + j: output channel j of token tok + u (W = 128, or 64 when narrow).
            J_FC1:
                for (int u = 0; u < T1N; u = u + 1)
                    for (int j = 0; j < `DFF; j = j + 1) if (u < int'(n1) && j < int'(w1)) begin
                        r = u*int'(w1) + j;
                        for (int g = 0; g < NG; g = g + 1) begin
                            pool_a[r][g] = {xq_out[u*`D + 4*g + 3], xq_out[u*`D + 4*g + 2],
                                            xq_out[u*`D + 4*g + 1], xq_out[u*`D + 4*g]};
                            pool_b[r][g] = fc1_w8_flat[(j*`D + 4*g)*8 +: 32];
                        end
                    end
            // Rows (u*64 + j)*2 + half: input channels 64*half .. 64*half+63 of output
            // channel j of token tok + u (a 128-term sum takes two rows).
            // Narrow: row u*64 + j, inputs 0 .. 63 only.
            J_FC2:
                for (int u = 0; u < T2N; u = u + 1)
                    for (int j = 0; j < `D; j = j + 1)
                        for (int half = 0; half < 2; half = half + 1) if (u < int'(n2) && (half == 0 || !narrow)) begin
                            r = narrow ? u*`D + j : (u*`D + j)*2 + half;
                            tk = int'(tok) + u;
                            for (int g = 0; g < NG; g = g + 1) begin
                                i = half*`D + 4*g;
                                pool_a[r][g] = (tk < `T) ? {gelu8_r[tk][i + 3], gelu8_r[tk][i + 2],
                                                            gelu8_r[tk][i + 1], gelu8_r[tk][i]} : 32'd0;
                                pool_b[r][g] = fc2_w8_flat[(j*`DFF + half*`D + 4*g)*8 +: 32];
                            end
                        end
            default: ;
        endcase

        // 3. The pool: every group multiplies once; every row sums its groups in pairs and
        //    then all 16 (the pair sums are the first level of the row's adder tree).
        for (r = 0; r < NROW; r = r + 1) begin
            s = 64'sd0;
            for (int g = 0; g < NG; g = g + 1) begin
                if (pool_m16) begin
                    // 16-bit operands on the group's four signed 8x8 multipliers (header):
                    // ah = a[15:8], al = a[7:0] - 128 (flip bit 7), the same for b.
                    ah = $signed(pool_a[r][g][15:8]);
                    al = $signed({~pool_a[r][g][7], pool_a[r][g][6:0]});
                    bh = $signed(pool_b[r][g][15:8]);
                    bl = $signed({~pool_b[r][g][7], pool_b[r][g][6:0]});
                    a64 = $signed(pool_a[r][g][15:0]);
                    b64 = $signed(pool_b[r][g][15:0]);
                    p = ((ah * bh) <<< 16) + ((ah * bl + al * bh) <<< 8) + al * bl
                        + ((a64 - 64'sd128) <<< 7) + ((b64 - 64'sd128) <<< 7) + 64'sd16384;
                end else begin
                    p = 64'sd0;
                    for (int k = 0; k < 4; k = k + 1) begin
                        a64 = $signed(pool_a[r][g][8*k +: 8]);
                        b64 = $signed(pool_b[r][g][8*k +: 8]);
                        p = p + a64 * b64;
                    end
                end
                if (g % 2 == 0)
                    pool_pair[r][g/2] = p;
                else
                    pool_pair[r][g/2] = pool_pair[r][g/2] + p;
                s = s + p;
            end
            pool_dot[r] = s;
        end

        // 4. Output rescalers (INT8 jobs) and the results of the job.
        case (job)
            J_QKV:
                for (int u = 0; u < TQ2; u = u + 1)
                    if (u < int'(qkv_n))
                        for (int mat = 0; mat < 3; mat = mat + 1)
                            for (int c = 0; c < HD; c = c + 1) begin
                                r = (u*3 + mat)*HD + c;
                                ch = int'(qkv_head)*HD + c;
                                ys_acc[r] = pool_dot[r];
                                case (mat)
                                    0: begin ys_m[r] = `ELEM_W(ym_q_flat, ch, 32); ys_b[r] = `ELEM(bq_flat, ch); end
                                    1: begin ys_m[r] = `ELEM_W(ym_k_flat, ch, 32); ys_b[r] = `ELEM(bk_flat, ch); end
                                    default: begin ys_m[r] = `ELEM_W(ym_v_flat, ch, 32); ys_b[r] = `ELEM(bv_flat, ch); end
                                endcase
                            end
            J_FC1:
                for (int u = 0; u < T1N; u = u + 1)
                    for (int j = 0; j < `DFF; j = j + 1) if (u < int'(n1) && j < int'(w1)) begin
                        r = u*int'(w1) + j;
                        ys_acc[r] = pool_dot[r];
                        ys_m[r] = `ELEM_W(ym_fc1_flat, j, 32);
                        ys_b[r] = `ELEM(fc1_b_flat, j);
                    end
            J_FC2:
                for (int u = 0; u < T2N; u = u + 1)
                    for (int j = 0; j < `D; j = j + 1) if (u < int'(n2)) begin
                        i = u*`D + j;
                        ys_acc[i] = narrow ? pool_dot[i] : pool_dot[2*i] + pool_dot[2*i + 1];
                        ys_m[i] = `ELEM_W(ym_fc2_flat, j, 32);
                        ys_b[i] = `ELEM(fc2_b_flat, j);
                    end
            default: ;
        endcase
        for (i = 0; i < NY; i = i + 1)
            ys_out[i] = rescale16(ys_acc[i], ys_m[i], ys_b[i]);

        for (int u = 0; u < TQ2; u = u + 1)
            for (int mat = 0; mat < 3; mat = mat + 1)
                for (int c = 0; c < HD; c = c + 1)
                    qkv_res[u][mat][c] = ys_out[(u*3 + mat)*HD + c];
        // S = Q K^T: in the provided block Q and K are 64-bit (y << 12) and the sum is shifted
        // by 36 + 2; with 16-bit operands that is the same as shifting by 14.
        for (int u = 0; u < TS; u = u + 1)
            for (int j = 0; j < `T; j = j + 1)
                score_res[u][j] = sat32(pool_dot[u*`T + j] >>> 14);
        for (int u = 0; u < TP; u = u + 1)
            for (int c = 0; c < HD; c = c + 1) begin
                r = (u*HD + c)*3;
                s = pool_dot[r] + pool_dot[r + 1] + pool_dot[r + 2]
                    + pool_pair[PV_TAIL + u*2 + c/8][c%8];
                ctx_res[u][c] = sat16(s >>> `FRAC);
            end
        for (int u = 0; u < T1N; u = u + 1)
            for (int j = 0; j < `DFF; j = j + 1)
                fc1_res[u][j] = (u < int'(n1) && j < int'(w1)) ? ys_out[u*int'(w1) + j] : 16'sd0;
        for (int u = 0; u < T2N; u = u + 1)
            for (int j = 0; j < `D; j = j + 1)
                fc2_res[u][j] = ys_out[u*`D + j];
    end

    // ------------------------------------------------------------------ softmax unit
    // H3 .. H5 exactly as in transformer_block_head_serial.sv.
    always_comb begin
        integer i, j;
        logic signed [63:0] maxv, sv, diff;
        centered_h_comb = '0;
        for (i = 0; i < `T; i = i + 1) begin
            maxv = $signed(`ELEM_W(score_h_r, i*`T, `SCORE_WIDTH));
            for (j = 1; j < `T; j = j + 1) begin
                sv = $signed(`ELEM_W(score_h_r, i*`T+j, `SCORE_WIDTH));
                if (sv > maxv)
                    maxv = sv;
            end
            for (j = 0; j < `T; j = j + 1) begin
                sv = $signed(`ELEM_W(score_h_r, i*`T+j, `SCORE_WIDTH));
                diff = sv - maxv;
                if (diff < -64'sd32768)
                    diff = -64'sd32768;
                `ELEM(centered_h_comb, i*`T+j) = diff[`WIDTH-1:0];
            end
        end
    end

    always_comb begin
        integer i, j;
        logic signed [`WIDTH-1:0] exp_val;
        logic [31:0] sum_val;
        exp_h_comb = '0;
        sum_exp_h_comb = '0;
        for (i = 0; i < `T; i = i + 1) begin
            sum_val = 32'd0;
            for (j = 0; j < `T; j = j + 1) begin
                exp_val = exp_lut_lookup($signed(`ELEM(centered_h_r, i*`T+j)));
                `ELEM(exp_h_comb, i*`T+j) = exp_val;
                sum_val = sum_val + {16'd0, exp_val};
            end
            `ELEM_W(sum_exp_h_comb, i, 32) = sum_val;
        end
    end

    always_comb begin
        integer i, j;
        logic [31:0] num, den;
        prob_h_comb = '0;
        for (i = 0; i < `T; i = i + 1) begin
            den = `ELEM_W(sum_exp_h_r, i, 32);
            for (j = 0; j < `T; j = j + 1) begin
                num = {16'd0, `ELEM(exp_h_r, i*`T+j)} << `FRAC;
                if (den == 32'd0)
                    `ELEM(prob_h_comb, i*`T+j) = {`WIDTH{1'b0}};
                else
                    `ELEM(prob_h_comb, i*`T+j) = num / den;
            end
        end
    end

    // ------------------------------------------------------------------ element-wise steps
    // LayerNorm1 works on the arriving image in the cycle it is accepted (block 0: on x_r, in LN0).
    norm_stage_50x64 u_norm1 (.x_flat(st_x), .w_flat(n1w_flat), .b_flat(n1b_flat), .y_flat(norm1_comb));
    residual_add_50x64 u_residual1 (.a_flat(x_r), .b_flat(ctx_r), .y_flat(att_out_comb));
    // LayerNorm2 works on att_out_r, or on the arriving image when the block keeps no head.
    norm_stage_50x64 u_norm2 (.x_flat(st_go ? st_x : att_out_r), .w_flat(n2w_flat), .b_flat(n2b_flat), .y_flat(norm2_comb));
    residual_add_50x64 u_residual2 (.a_flat(att_out_r), .b_flat(fc2_r), .y_flat(y_comb));

    // mlp_width must be 0, 64 or 128 (written by export_rtl_data.py).
    always_ff @(posedge clk)
        if (!rst && in_valid && in_ready && mlp_width != 8'd0 && mlp_width != 8'd64 && mlp_width != 8'd128)
            $fatal(1, "mlp_width must be 0, 64 or 128, not %0d", mlp_width);

    // The QKV of a later head always finishes in H3 and H4 (2 x TQ2 >= 50), so H6 never has to
    // wait for it; the H6 -> H1W transition below is kept only as a safe fallback.
    always_ff @(posedge clk)
        if (!rst && state == S_H6 && int'(tok) + TP >= int'(nq) && next_head < `HEADS && qkv_run)
            $fatal(1, "QKV of the next head still running after H6");

    // Q, K and V share one input quantizer (see the header).
    always_ff @(posedge clk)
        if (!rst && state == S_H1W && (xm_k != xm_q || xm_v != xm_q))
            $fatal(1, "x_mult of Q, K and V differ (%0d %0d %0d); they share one quantizer", xm_q, xm_k, xm_v);

    // ------------------------------------------------------------------ state machine
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_IDLE;
            tok <= '0;
            score_tok <= '0;
            h_cur <= '0;
            mask_r <= '0;
            masks_r <= '0;
            image_id_r <= 16'd0;
            qkv_run <= 1'b0;
            qkv_first <= 1'b0;
            qkv_tok <= '0;
            qkv_head <= '0;
            qkv_vb <= 1'b0;
            vb <= 1'b0;
            cls_r <= 1'b0;
            x_r <= '0;
            norm1_r <= '0;
            score_h_r <= '0; centered_h_r <= '0;
            exp_h_r <= '0; sum_exp_h_r <= '0; prob_h_r <= '0;
            ctx_r <= '0;
            att_out_r <= '0;
            norm2_r <= '0;
            fc1_r <= '0;
            fc2_r <= '0;
            y_r <= '0;
        end else begin
            // QKV job: store this cycle's tokens (and, for the first head, their int8 input).
            if (job == J_QKV) begin
                for (int u = 0; u < TQ2; u = u + 1)
                    if (u < int'(qkv_n) && int'(qkv_tok) + u < `T)
                        for (int c = 0; c < HD; c = c + 1) begin
                            q16_r[int'(qkv_tok) + u][c] <= qkv_res[u][0][c];
                            k16_r[int'(qkv_tok) + u][c] <= qkv_res[u][1][c];
                            v16_r[qkv_vb][int'(qkv_tok) + u][c] <= qkv_res[u][2][c];
                        end
                if (qkv_first)
                    for (int u = 0; u < TQ; u = u + 1)
                        if (int'(qkv_tok) + u < `T)
                            for (int d = 0; d < `D; d = d + 1)
                                xq1_r[int'(qkv_tok) + u][d] <= xq_out[u*`D + d];
                if (int'(qkv_tok) + int'(qkv_n) >= `T) begin
                    qkv_run <= 1'b0;
                    qkv_tok <= '0;
                end else begin
                    qkv_tok <= qkv_tok + qkv_n;
                end
            end
            // SCORE job: store this cycle's rows.
            if (job == J_SCORE)
                for (int u = 0; u < TS; u = u + 1)
                    if (int'(sc_base) + u < `T)
                        for (int j = 0; j < `T; j = j + 1)
                            score_h_r[((int'(sc_base) + u)*`T + j)*`SCORE_WIDTH +: `SCORE_WIDTH] <= score_res[u][j];

            case (state)
                // Accept an image and compute LayerNorm1 of it. With every head of the block
                // pruned the attention adds zero, residual 1 returns x unchanged, and the
                // block computes LayerNorm2 of x instead and goes straight to FC1.
                S_IDLE: begin
                    if (in_valid) begin
                        x_r <= x_flat;
                        image_id_r <= in_image_id;
                        masks_r <= in_masks;
                        mask_r <= in_masks[BLOCK_IDX*`HEADS +: `HEADS];
                        ctx_r <= '0;
                        tok <= '0;
                        score_tok <= '0;
                        vb <= 1'b0;
                        cls_r <= in_cls;
                        if (in_cls)
                            fc2_r <= '0;            // rows 1 .. 49 of the MLP output stay 0
                        if (FIRST)
                            state <= S_LN0;         // the start below runs in LN0
                    end
                end
                S_LN0: ;                            // block 0 only, see the start below
                // Wait for Q, K and V of h_cur.
                S_H1W: begin
                    if (!qkv_run || int'(qkv_tok) + int'(qkv_n) >= `T)
                        state <= S_H2;
                end
                S_H2: begin
                    if (int'(score_tok) + TS >= int'(nq)) begin
                        score_tok <= '0;
                        state <= S_H3;
                        // Q and K of h_cur are no longer needed: start the next head's QKV.
                        if (next_head < `HEADS) begin
                            qkv_run <= 1'b1;
                            qkv_first <= 1'b0;
                            qkv_tok <= '0;
                            qkv_head <= next_head;
                            qkv_vb <= ~vb;
                        end
                    end else begin
                        score_tok <= score_tok + 7'(TS);
                    end
                end
                S_H3: begin
                    centered_h_r <= centered_h_comb;
                    state <= S_H4;
                end
                S_H4: begin
                    exp_h_r <= exp_h_comb;
                    sum_exp_h_r <= sum_exp_h_comb;
                    state <= S_H5;
                end
                S_H5: begin
                    prob_h_r <= prob_h_comb;
                    // The first TS score rows of the next head were computed in this cycle.
                    if (job == J_SCORE)
                        score_tok <= 7'(TS);
                    tok <= '0;
                    state <= S_H6;
                end
                S_H6: begin
                    for (int u = 0; u < TP; u = u + 1)
                        if (int'(tok) + u < int'(nq))
                            for (int c = 0; c < HD; c = c + 1)
                                ctx_r[((int'(tok) + u)*`D + int'(h_cur)*HD + c)*`WIDTH +: `WIDTH] <= ctx_res[u][c];
                    if (int'(tok) + TP >= int'(nq)) begin
                        tok <= '0;
                        if (next_head < `HEADS) begin
                            h_cur <= next_head;
                            vb <= qkv_vb;
                            if (qkv_run) begin
                                state <= S_H1W;
                            end else if (int'(score_tok) >= int'(nq)) begin
                                // Every needed score row of the next head was computed in H5:
                                // skip H2, and start the QKV of the head after it.
                                score_tok <= '0;
                                state <= S_H3;
                                if (next2_head < `HEADS) begin
                                    qkv_run <= 1'b1;
                                    qkv_first <= 1'b0;
                                    qkv_tok <= '0;
                                    qkv_head <= next2_head;
                                    qkv_vb <= ~qkv_vb;
                                end
                            end else begin
                                state <= S_H2;
                            end
                        end else begin
                            state <= S_RES1;
                        end
                    end else begin
                        tok <= tok + 7'(TP);
                    end
                end
                // Without an MLP (mlp_width = 0) the block output is residual 1.
                S_RES1: begin
                    att_out_r <= att_out_comb;
                    if (mlp_width == 8'd0) begin
                        y_r <= att_out_comb;
                        state <= S_DONE;
                    end else begin
                        state <= S_LN2;
                    end
                end
                S_LN2: begin
                    norm2_r <= norm2_comb;
                    tok <= '0;
                    state <= S_FC1;
                end
                // Narrow MLP: channels 64 .. 127 of fc1_r are written as 0 (their true value).
                S_FC1: begin
                    for (int u = 0; u < T1N; u = u + 1)
                        if (u < int'(n1) && int'(tok) + u < int'(nq))
                            for (int j = 0; j < `DFF; j = j + 1)
                                fc1_r[((int'(tok) + u)*`DFF + j)*`WIDTH +: `WIDTH] <= fc1_res[u][j];
                    if (int'(tok) + int'(n1) >= int'(nq)) begin
                        tok <= '0;
                        state <= S_GELU;
                    end else begin
                        tok <= tok + n1;
                    end
                end
                // GELU and the FC2 input quantizer by one table lookup per element.
                S_GELU: begin
                    for (int t = 0; t < `T; t = t + 1)
                        for (int j = 0; j < `DFF; j = j + 1)
                            gelu8_r[t][j] <= gelu_q8[int'($signed(`ELEM(fc1_r, t*`DFF + j))) + 32768];
                    tok <= '0;
                    state <= S_FC2;
                end
                S_FC2: begin
                    for (int u = 0; u < T2N; u = u + 1)
                        if (u < int'(n2) && int'(tok) + u < int'(nq))
                            for (int j = 0; j < `D; j = j + 1)
                                fc2_r[((int'(tok) + u)*`D + j)*`WIDTH +: `WIDTH] <= fc2_res[u][j];
                    if (int'(tok) + int'(n2) >= int'(nq)) begin
                        tok <= '0;
                        state <= S_RES2;
                    end else begin
                        tok <= tok + n2;
                    end
                end
                S_RES2: begin
                    y_r <= y_comb;
                    state <= S_DONE;
                end
                S_DONE: begin
                    if (out_ready)
                        state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase

            // Start the computation of the image (it overrides the state set above).
            if (st_go) begin
                norm1_r <= norm1_comb;
                h_cur <= st_first_head;
                if (st_first_head < `HEADS) begin
                    qkv_run <= 1'b1;
                    qkv_first <= 1'b1;
                    qkv_tok <= '0;
                    qkv_head <= st_first_head;
                    qkv_vb <= 1'b0;
                    state <= S_H1W;
                end else if (mlp_width == 8'd0) begin
                    // No head and no MLP: the block passes the image on unchanged.
                    y_r <= st_x;
                    state <= S_DONE;
                end else begin
                    // No head: residual 1 returns x, so LayerNorm2 works on x directly.
                    att_out_r <= st_x;
                    norm2_r <= norm2_comb;
                    state <= S_FC1;
                end
            end
        end
    end

endmodule
