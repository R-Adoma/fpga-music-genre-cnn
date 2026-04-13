/*
 * genre_cnn_top.v
 * ---------------
 * Top-level wrapper for the music genre CNN accelerator.
 *
 * PS interface
 * ------------
 *  AXI-Stream slave  : PS streams 128×128 = 16384 uint8 pixels, one per beat.
 *  AXI-Lite slave    : PS reads back inference result.
 *
 *    Offset 0x00  [0]     : done flag (1 = result ready, cleared on next frame start)
 *    Offset 0x04  [3:0]   : genre index (0..9), stable while done=1
 *
 * Pipeline chain
 * --------------
 *  AXIS pixel → conv1_buf → conv1_calc → conv1_pool
 *             → conv2_buf → conv2_calc → conv2_pool
 *             → conv3_buf → conv3_calc → conv3_pool
 *             → gap → fc → argmax → AXI-Lite result register
 *
 */

`timescale 1ns/1ps

module genre_cnn_top #(
    // Weight file paths - override for simulation or if synthesis CWD differs.
    parameter CONV1_W = "conv1_weights.mem",
    parameter CONV1_B = "conv1_biases.mem",
    parameter CONV2_W = "conv2_weights.mem",
    parameter CONV2_B = "conv2_biases.mem",
    parameter CONV3_W = "conv3_weights.mem",
    parameter CONV3_B = "conv3_biases.mem",
    parameter FC_W    = "fc_weights.mem",
    parameter FC_B    = "fc_biases.mem"
)(
    input  wire        clk,
    input  wire        rst_n,

    // Direct status outputs.
    output wire        done_out,
    output wire [3:0]  genre_out,

    // AXI-Stream slave (pixel input from PS)
    input  wire [7:0]  s_axis_tdata,
    input  wire        s_axis_tvalid,
    input  wire        s_axis_tlast,   // asserted by DMA on final beat; accepted, not used
    output wire        s_axis_tready,

    // AXI-Lite slave (result readback)
    input  wire [3:0]  s_axil_araddr,
    input  wire        s_axil_arvalid,
    output reg         s_axil_arready,
    output reg  [31:0] s_axil_rdata,
    output reg  [1:0]  s_axil_rresp,
    output reg         s_axil_rvalid,
    input  wire        s_axil_rready
);

// AXI-Stream: always ready (pipeline never applies backpressure on pixel input)
assign s_axis_tready = 1'b1;

wire px_valid = s_axis_tvalid;
wire [7:0] px_data = s_axis_tdata;

// Conv1 buf + calc
wire [7:0]  c1b_w00, c1b_w01, c1b_w02;
wire [7:0]  c1b_w10, c1b_w11, c1b_w12;
wire [7:0]  c1b_w20, c1b_w21, c1b_w22;
wire        c1b_valid;

conv1_buf u_c1_buf (
    .clk(clk), .rst_n(rst_n),
    .valid_in(px_valid), .pixel_in(px_data),
    .w00(c1b_w00), .w01(c1b_w01), .w02(c1b_w02),
    .w10(c1b_w10), .w11(c1b_w11), .w12(c1b_w12),
    .w20(c1b_w20), .w21(c1b_w21), .w22(c1b_w22),
    .valid_out(c1b_valid)
);

wire [16*12-1:0] c1_data;
wire             c1_valid;

conv1_calc #(.WEIGHT_FILE(CONV1_W), .BIAS_FILE(CONV1_B)) u_c1_calc (
    .clk(clk), .rst_n(rst_n),
    .valid_in(c1b_valid),
    .w00(c1b_w00), .w01(c1b_w01), .w02(c1b_w02),
    .w10(c1b_w10), .w11(c1b_w11), .w12(c1b_w12),
    .w20(c1b_w20), .w21(c1b_w21), .w22(c1b_w22),
    .data_out(c1_data), .valid_out(c1_valid)
);

// Conv1 pool
wire [16*12-1:0] p1_data;
wire             p1_valid;

conv1_pool u_p1 (
    .clk(clk), .rst_n(rst_n),
    .valid_in(c1_valid), .data_in(c1_data),
    .data_out(p1_data), .valid_out(p1_valid)
);

// Conv2 buf + calc
wire [8-1:0]   c2b_px;
wire [4-1:0]   c2b_ic;
wire [3:0]     c2b_tap;
wire           c2b_first, c2b_last, c2b_valid;

conv2_buf u_c2_buf (
    .clk(clk), .rst_n(rst_n),
    .valid_in(p1_valid), .data_in(p1_data),
    .px_out(c2b_px), .ic_out(c2b_ic), .tap_out(c2b_tap),
    .first_out(c2b_first), .last_out(c2b_last),
    .valid_out(c2b_valid),
    .win_idx_out(), .busy(), .done()
);

wire [32*12-1:0] c2_data;
wire             c2_valid;

conv2_calc #(.WEIGHT_FILE(CONV2_W), .BIAS_FILE(CONV2_B)) u_c2_calc (
    .clk(clk), .rst_n(rst_n),
    .valid_in(c2b_valid),
    .px_in(c2b_px), .ic_in(c2b_ic), .tap_in(c2b_tap),
    .first_in(c2b_first), .last_in(c2b_last),
    .data_out(c2_data), .valid_out(c2_valid)
);

// Conv2 pool
wire [32*12-1:0] p2_data;
wire             p2_valid;

conv2_pool u_p2 (
    .clk(clk), .rst_n(rst_n),
    .valid_in(c2_valid), .data_in(c2_data),
    .data_out(p2_data), .valid_out(p2_valid)
);

// Conv3 buf + calc
wire [8-1:0]  c3b_px;
wire [5-1:0]  c3b_ic;
wire [3:0]    c3b_tap;
wire          c3b_first, c3b_last, c3b_valid;

conv3_buf u_c3_buf (
    .clk(clk), .rst_n(rst_n),
    .valid_in(p2_valid), .data_in(p2_data),
    .px_out(c3b_px), .ic_out(c3b_ic), .tap_out(c3b_tap),
    .first_out(c3b_first), .last_out(c3b_last),
    .valid_out(c3b_valid),
    .win_idx_out(), .busy(), .done()
);

wire [64*12-1:0] c3_data;
wire             c3_valid;

conv3_calc #(.WEIGHT_FILE(CONV3_W), .BIAS_FILE(CONV3_B)) u_c3_calc (
    .clk(clk), .rst_n(rst_n),
    .valid_in(c3b_valid),
    .px_in(c3b_px), .ic_in(c3b_ic), .tap_in(c3b_tap),
    .first_in(c3b_first), .last_in(c3b_last),
    .data_out(c3_data), .valid_out(c3_valid)
);

// Conv3 pool
wire [64*12-1:0] p3_data;
wire             p3_valid;

conv3_pool u_p3 (
    .clk(clk), .rst_n(rst_n),
    .valid_in(c3_valid), .data_in(c3_data),
    .data_out(p3_data), .valid_out(p3_valid)
);

// GAP
wire [64*12-1:0] gap_data;
wire             gap_valid;

gap u_gap (
    .clk(clk), .rst_n(rst_n),
    .valid_in(p3_valid), .data_in(p3_data),
    .data_out(gap_data), .valid_out(gap_valid)
);

// FC
wire [10*20-1:0] fc_data;
wire             fc_valid;

fc #(.WEIGHT_FILE(FC_W), .BIAS_FILE(FC_B)) u_fc (
    .clk(clk), .rst_n(rst_n),
    .valid_in(gap_valid), .data_in(gap_data),
    .data_out(fc_data), .valid_out(fc_valid)
);

// Argmax
wire [3:0] genre_idx;
wire       genre_valid;

argmax u_argmax (
    .clk(clk), .rst_n(rst_n),
    .valid_in(fc_valid), .data_in(fc_data),
    .genre_out(genre_idx), .valid_out(genre_valid)
);

// Result register
reg       done_flag;
reg [3:0] genre_reg;

assign done_out  = done_flag;
assign genre_out = genre_reg;

always @(posedge clk) begin
    if (!rst_n) begin
        done_flag <= 1'b0;
        genre_reg <= 4'd0;
    end else begin
        if (px_valid && done_flag)
            done_flag <= 1'b0;   // clear on next frame start
        if (genre_valid) begin
            genre_reg <= genre_idx;
            done_flag <= 1'b1;
        end
    end
end

// AXI-Lite read channel (AR → R, single-cycle)
always @(posedge clk) begin
    if (!rst_n) begin
        s_axil_arready <= 1'b0;
        s_axil_rvalid  <= 1'b0;
        s_axil_rdata   <= 32'd0;
        s_axil_rresp   <= 2'b00;
    end else begin
        s_axil_arready <= 1'b0;
        if (s_axil_arvalid && !s_axil_rvalid) begin
            s_axil_arready <= 1'b1;
            s_axil_rresp   <= 2'b00;
            case (s_axil_araddr[3:2])
                2'd0: s_axil_rdata <= {31'd0, done_flag};
                2'd1: s_axil_rdata <= {28'd0, genre_reg};
                default: s_axil_rdata <= 32'd0;
            endcase
            s_axil_rvalid <= 1'b1;
        end else if (s_axil_rvalid && s_axil_rready) begin
            s_axil_rvalid <= 1'b0;
        end
    end
end

endmodule
