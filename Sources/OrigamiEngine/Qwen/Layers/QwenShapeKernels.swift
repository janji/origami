/// Sizes the kernels and layers derive from the shape served (`ModelLayout.shape`).
extension QwenShape {
    /// Floats of one GDN layer's recurrent state: value heads x value width x key width (Flash: 48 x 128 x 128).
    var gdnStateCount: Int { gdnValueHeads * gdnValueDim * gdnKeyDim }
    /// The GDN convolution's history: the last `convKernel - 1` rows of its channels (Flash: 3 x 10,240).
    var gdnTailCount: Int { (convKernel - 1) * gdnConv }
}

/// The shape served, read where a layer sizes its buffers and dispatches.
var dims: QwenShape { ModelLayout.shape }
