/*
 * conv2_buf.v
 * -----------
 * Conv2 input scheduler + feature-map storage.
 *
 * Stores a 16x63x63 feature map (8-bit activations) and emits one activation
 * per cycle in the order:
 *
 *   for each output window (row-major over 61x61):
 *     for ic = 0..15:
 *       for tap = 0..8:   // 3x3 taps, row-major
 *         emit pixel(ic, row+dr[tap], col+dc[tap])
 *
 * The emitted stream is consumed by conv2_calc, which keeps 32 accumulators
 * in parallel and time-multiplexes over (ic, tap).
 */

module conv2_buf #(
//
    parameter IN_CH   = 16,
    parameter IN_W    = 63,
    parameter IN_H    = 63,
    parameter DATA_W  = 8,    // storage width per channel
    parameter DATA_IN = 12    // input width from conv1_pool (12-bit signed, non-negative after ReLU)
)(
    input  wire                           clk,
    input  wire                           rst_n,

    // Streaming input from conv1_pool.
    // One word per valid_in pulse: all IN_CH channels packed, DATA_IN bits each.
    // Pixels arrive row-major over the IN_W×IN_H feature map.
    // Each channel is converted from DATA_IN to DATA_W using saturating clamp
    // before storage:
    //   negative -> 0, above max DATA_W value -> max, otherwise pass-through.
    // Auto-starts the scan after the last pixel of the frame is loaded.
    input  wire                           valid_in,
    input  wire [IN_CH*DATA_IN-1:0]       data_in,

    // Stream output to conv2_calc.
    output reg  [DATA_W-1:0]              px_out,
    output reg  [$clog2(IN_CH)-1:0]       ic_out,
    output reg  [3:0]                     tap_out,       // 0..8
    output reg                            first_out,     // first term of a window
    output reg                            last_out,      // last term of a window
    output reg  [$clog2((IN_W-2)*(IN_H-2))-1:0] win_idx_out,
    output reg                            valid_out,

    output reg                            busy,
    output reg                            done           // one-cycle pulse when full scan ends
);

localparam FM_SIZE = IN_W * IN_H;          // 63×63 = 3969
localparam OUT_W   = IN_W - 2;             // 61
localparam OUT_H   = IN_H - 2;             // 61

// Feature-map storage by spatial address:
//   fmap[pixel_addr] = packed IN_CH×DATA_W activations for that pixel location.

//Below is to try and alleviate syntheis pain via inference hint
(* ram_style = "block" *) reg [IN_CH*DATA_W-1:0] fmap [0:FM_SIZE-1];

// Load-phase pixel counter.
reg [$clog2(FM_SIZE)-1:0] load_addr;

// Scheduler state.
reg [$clog2(OUT_H)-1:0] row_cnt;
reg [$clog2(OUT_W)-1:0] col_cnt;
reg [$clog2(IN_CH)-1:0] ic_cnt;
reg [3:0]               tap_cnt;  // 0..8

reg [1:0] tap_dr, tap_dc;
always @* begin
    case (tap_cnt)
        4'd0: begin tap_dr = 2'd0; tap_dc = 2'd0; end
        4'd1: begin tap_dr = 2'd0; tap_dc = 2'd1; end
        4'd2: begin tap_dr = 2'd0; tap_dc = 2'd2; end
        4'd3: begin tap_dr = 2'd1; tap_dc = 2'd0; end
        4'd4: begin tap_dr = 2'd1; tap_dc = 2'd1; end
        4'd5: begin tap_dr = 2'd1; tap_dc = 2'd2; end
        4'd6: begin tap_dr = 2'd2; tap_dc = 2'd0; end
        4'd7: begin tap_dr = 2'd2; tap_dc = 2'd1; end
        default: begin tap_dr = 2'd2; tap_dc = 2'd2; end // tap 8
    endcase
end

wire [$clog2(FM_SIZE)-1:0] rd_addr;
assign rd_addr = (row_cnt + tap_dr) * IN_W + (col_cnt + tap_dc);

wire [IN_CH*DATA_W-1:0] data_in_trunc;
genvar gch;
generate
    for (gch = 0; gch < IN_CH; gch = gch + 1) begin : G_TRUNC
        wire [DATA_IN-1:0] din_ch;
        assign din_ch = data_in[gch*DATA_IN +: DATA_IN];

        if (DATA_IN > DATA_W) begin : G_SAT_DOWN
            // Clamp signed DATA_IN value into unsigned DATA_W range.
            assign data_in_trunc[gch*DATA_W +: DATA_W] =
                din_ch[DATA_IN-1] ? {DATA_W{1'b0}} :
                (|din_ch[DATA_IN-1:DATA_W]) ? {DATA_W{1'b1}} :
                din_ch[DATA_W-1:0];
        end else if (DATA_IN == DATA_W) begin : G_PASS
            assign data_in_trunc[gch*DATA_W +: DATA_W] = din_ch;
        end else begin : G_ZEXT
            assign data_in_trunc[gch*DATA_W +: DATA_W] =
                {{(DATA_W-DATA_IN){1'b0}}, din_ch};
        end
    end
endgenerate

wire [IN_CH*DATA_W-1:0] rd_word;
assign rd_word = fmap[rd_addr];

wire [DATA_W-1:0] px_sel;
assign px_sel = rd_word[ic_cnt*DATA_W +: DATA_W];

always @(posedge clk) begin
    if (!rst_n) begin
        row_cnt      <= {($clog2(OUT_H)){1'b0}};
        col_cnt      <= {($clog2(OUT_W)){1'b0}};
        ic_cnt       <= {($clog2(IN_CH)){1'b0}};
        tap_cnt      <= 4'd0;

        load_addr    <= {$clog2(FM_SIZE){1'b0}};
        px_out       <= {DATA_W{1'b0}};
        ic_out       <= {($clog2(IN_CH)){1'b0}};
        tap_out      <= 4'd0;
        first_out    <= 1'b0;
        last_out     <= 1'b0;
        win_idx_out  <= {($clog2((IN_W-2)*(IN_H-2))){1'b0}};
        valid_out    <= 1'b0;
        busy         <= 1'b0;
        done         <= 1'b0;
    end else begin
        done <= 1'b0;

        // LOAD PHASE: accept streaming pixels from conv1_pool.
        // Write all IN_CH channels in one cycle using saturating DATA_IN->DATA_W conversion.
        // Auto-start the scan when the last pixel arrives.
        if (valid_in && !busy) begin
            fmap[load_addr] <= data_in_trunc;

            if (load_addr == FM_SIZE - 1) begin
                load_addr   <= {$clog2(FM_SIZE){1'b0}};
                busy        <= 1'b1;
                row_cnt     <= {($clog2(OUT_H)){1'b0}};
                col_cnt     <= {($clog2(OUT_W)){1'b0}};
                ic_cnt      <= {($clog2(IN_CH)){1'b0}};
                tap_cnt     <= 4'd0;
                win_idx_out <= {($clog2((IN_W-2)*(IN_H-2))){1'b0}};
            end else begin
                load_addr <= load_addr + 1'b1;
            end
        end

        if (busy) begin
            valid_out <= 1'b1;
            px_out    <= px_sel;
            ic_out    <= ic_cnt;
            tap_out   <= tap_cnt;
            first_out <= (ic_cnt == {($clog2(IN_CH)){1'b0}}) && (tap_cnt == 4'd0);
            last_out  <= (ic_cnt == IN_CH-1) && (tap_cnt == 4'd8);

            // Advance tap -> channel -> window (col,row).
            if (tap_cnt == 4'd8) begin
                tap_cnt <= 4'd0;
                if (ic_cnt == IN_CH-1) begin
                    ic_cnt <= {($clog2(IN_CH)){1'b0}};

                    // Move to next output window.
                    if (col_cnt == OUT_W-1) begin
                        col_cnt <= {($clog2(OUT_W)){1'b0}};
                        if (row_cnt == OUT_H-1) begin
                            row_cnt <= {($clog2(OUT_H)){1'b0}};
                            busy    <= 1'b0;
                            done    <= 1'b1;
                        end else begin
                            row_cnt <= row_cnt + 1'b1;
                        end
                    end else begin
                        col_cnt <= col_cnt + 1'b1;
                    end

                    if (!((row_cnt == OUT_H-1) && (col_cnt == OUT_W-1)))
                        win_idx_out <= win_idx_out + 1'b1;
                end else begin
                    ic_cnt <= ic_cnt + 1'b1;
                end
            end else begin
                tap_cnt <= tap_cnt + 1'b1;
            end
        end else begin
            valid_out <= 1'b0;
            first_out <= 1'b0;
            last_out  <= 1'b0;
        end
    end
end

endmodule
