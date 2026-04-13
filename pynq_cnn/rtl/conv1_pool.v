/*
 * conv1_pool.v
 * ------------
 * Fused ReLU + 2×2 MaxPool (stride 2) for Conv1.
 *
 * Input  : 126×126 feature map, 16 channels × 12-bit signed, pixel-serial.
 *          One packed word (16×12 = 192-bit bus) per valid_in pulse.
 * Output : 63×63 feature map, 16 channels × 12-bit (non-negative after ReLU),
 *          one packed word per valid_out pulse.
 *
 * ReLU is fused into the max comparison:
 *   max(relu(a), relu(b), relu(c), relu(d)) == relu(max(a,b,c,d))
 * so we clamp each of the four values to zero before comparing.
 *
 * MaxPool 2×2 stride 2 — streaming algorithm
 * -------------------------------------------
 * For each 2×2 block (top-left at even_row, even_col):
 *
 *   top-left  = lbuf[col-1]   ← written during the previous even row
 *   top-right = lbuf[col]     ← written during the previous even row
 *   bot-left  = prev_pix      ← registered one cycle ago (odd row, even col)
 *   bot-right = data_in       ← current pixel (odd row, odd col)
 *
 * valid_out fires once per 2×2 block, at (odd_row, odd_col) positions.
 * Output rate: 63 cols × 63 rows = 3,969 words per frame.
 *
 * Line buffer: 126 × 192-bit = ~24 KB → infers as BRAM on Zynq-7020.
 */

module conv1_pool #(
    parameter IN_W   = 126,    // conv1 feature map width  (128 - 3 + 1)
    parameter IN_H   = 126,    // conv1 feature map height
    parameter OUT_CH = 16,
    parameter DATA_W = 12      // bits per channel (signed 12-bit from conv1_calc)
)(
    input  wire clk,
    input  wire rst_n,
    input  wire valid_in,
    input  wire [OUT_CH*DATA_W-1:0] data_in,    // 16ch × 12-bit from conv1_calc

    output reg  [OUT_CH*DATA_W-1:0] data_out,   // 16ch × 12-bit, non-negative
    output reg                      valid_out
);

// Line buffer — stores one full even row.
// Packed as one 192-bit word per column position so synthesis can infer BRAM.
reg [OUT_CH*DATA_W-1:0] lbuf [0:IN_W-1];

// Holds the even-column pixel on an odd row (bottom-left of the 2×2 block).
reg [OUT_CH*DATA_W-1:0] prev_pix;

// Position counters 
reg [6:0] col_cnt;
reg [6:0] row_cnt;

// Unpack input bus into per-channel signed wires.
wire signed [DATA_W-1:0] din [0:OUT_CH-1];
genvar g;
generate
    for (g = 0; g < OUT_CH; g = g + 1)
        assign din[g] = $signed(data_in[g*DATA_W +: DATA_W]);
endgenerate

// Combinational temporaries used in per-channel pooling math.
integer ch;
reg signed [DATA_W-1:0] v_a, v_b, v_c, v_d, vmax;
reg [OUT_CH*DATA_W-1:0] out_next;

// Main sequential logic
always @(posedge clk) begin
    if (!rst_n) begin
        col_cnt   <= 7'd0;
        row_cnt   <= 7'd0;
        valid_out <= 1'b0;
        data_out  <= {(OUT_CH*DATA_W){1'b0}};
        prev_pix  <= {(OUT_CH*DATA_W){1'b0}};
    end else if (valid_in) begin

        valid_out <= 1'b0;   // default: no output this cycle

        if (row_cnt[0] == 1'b0) begin
            // EVEN ROW: buffer entire row for later comparison on the odd row.
            lbuf[col_cnt] <= data_in;

        end else begin
            // ODD ROW
            if (col_cnt[0] == 1'b0) begin
                // EVEN COLUMN: save pixel as the bottom-left of the upcoming block.
                prev_pix <= data_in;

            end else begin
                // ODD COLUMN: all four 2×2 values are available.
                // Compute per-channel ReLU + 4-way max, register result.
                //
                //   lbuf[col_cnt-1]  = (even_row, col-1) — top-left
                //   lbuf[col_cnt]    = (even_row, col  ) — top-right
                //   prev_pix         = (odd_row,  col-1) — bot-left
                //   data_in          = (odd_row,  col  ) — bot-right
                //
                for (ch = 0; ch < OUT_CH; ch = ch + 1) begin
                    // Unpack one channel from each of the four sources.
                    v_a = $signed(lbuf[col_cnt - 7'd1][ch*DATA_W +: DATA_W]);
                    v_b = $signed(lbuf[col_cnt       ][ch*DATA_W +: DATA_W]);
                    v_c = $signed(prev_pix            [ch*DATA_W +: DATA_W]);
                    v_d = din[ch];

                    // ReLU: clamp negatives to zero (test the sign bit).
                    if (v_a[DATA_W-1]) v_a = {DATA_W{1'b0}};
                    if (v_b[DATA_W-1]) v_b = {DATA_W{1'b0}};
                    if (v_c[DATA_W-1]) v_c = {DATA_W{1'b0}};
                    if (v_d[DATA_W-1]) v_d = {DATA_W{1'b0}};

                    // 4-way max (all values non-negative, so signed > works).
                    vmax = v_a;
                    if ($signed(v_b) > $signed(vmax)) vmax = v_b;
                    if ($signed(v_c) > $signed(vmax)) vmax = v_c;
                    if ($signed(v_d) > $signed(vmax)) vmax = v_d;

                    out_next[ch*DATA_W +: DATA_W] = vmax;
                end

                data_out  <= out_next;
                valid_out <= 1'b1;
            end
        end

        // Update position counters.
        if (col_cnt == IN_W - 1) begin
            col_cnt <= 7'd0;
            row_cnt <= (row_cnt == IN_H - 1) ? 7'd0 : row_cnt + 7'd1;
        end else begin
            col_cnt <= col_cnt + 7'd1;
        end

    end else begin
        valid_out <= 1'b0;
    end
end

endmodule
