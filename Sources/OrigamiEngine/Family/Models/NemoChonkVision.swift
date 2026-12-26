import Foundation
import Metal
import MetalPerformanceShadersGraph

/// How NemoChonk sees an image, after llama.cpp's `pixtral` projector (tools/mtmd: `mtmd_image_preprocessor_longest_edge`
/// and `models/pixtral.cpp`): the picture is scaled to fit the projector's longest edge and its sides up to multiples
/// of 28 pixels (14-pixel patches merged 2 x 2), with no padding, and the language model reads
///
///     per row of the merged grid its tokens, an [IMG_BREAK] row between two rows, then the text token [IMG_END]
///
/// with the span's rows as embeddings in place of token rows (the [IMG_BREAK] rows are the projector's own). As
/// DeepSeek's, the span takes one id of its own above the vocabulary (`DeepSeekImage.token`).
package enum NemoChonkImage {
    package static let patch = 14, merge = 2
    /// The chat template's spelling of an image, and the token that follows the span.
    package static let marker = "[IMG]", end = "[IMG_END]"

    /// The span's rows for a picture of `height` x `width` pixels (multiples of 28): the merged tokens and the breaks
    /// between rows; [IMG_END] is not counted.
    package static func tokens(height: Int, width: Int) -> Int {
        let (rows, columns) = (height / (patch * merge), width / (patch * merge))
        return rows * columns + rows - 1
    }

    /// `mtmd_image_preprocessor_longest_edge::get_target_size` and `calc_size_preserved_ratio`, in their float types:
    /// the size in pixels an image of `height` x `width` is scaled to.
    package static func size(height: Int, width: Int, shape: NemoChonkVisionEncoder.Shape) throws -> (height: Int, width: Int) {
        guard height > 0, width > 0 else { throw EngineError("Image is empty") }
        let align = patch * merge
        var (w, h) = (width, height)
        let ratio = Double(max(w, h)) / Double(shape.longestEdge)
        if ratio > 1 {
            func resize(_ edge: Int) -> Int {
                shape.roundHalfEven
                    ? max(1, Int((Double(edge) / ratio).rounded(.toNearestOrEven))) : Int((Double(edge) / ratio).rounded(.down))
            }
            (w, h) = (resize(w), resize(h))
            guard w > 0, h > 0 else { throw EngineError("Image is empty after scaling") }
        }
        let longest = Float(min(shape.longestEdge, max(w, h)))
        let scale = min(longest / Float(w), longest / Float(h))
        var (wBar, hBar) = (
            Int((Float(w) * scale / Float(align)).rounded(.up)) * align, Int((Float(h) * scale / Float(align)).rounded(.up)) * align
        )
        let maximumPixels = shape.maximumTokens * align * align
        if hBar * wBar > maximumPixels {
            let beta = (Float(h) * Float(w) / Float(maximumPixels)).squareRoot()
            hBar = max(align, Int((Float(h) / beta / Float(align)).rounded(.down)) * align)
            wBar = max(align, Int((Float(w) / beta / Float(align)).rounded(.down)) * align)
        }
        // `limit_long_edge`
        if hBar * wBar > maximumPixels {
            let longEdge = max(align, maximumPixels / min(wBar, hBar) / align * align)
            if wBar > hBar { wBar = longEdge } else { hBar = longEdge }
        }
        return (hBar, wBar)
    }

    /// The picture scaled to `size` and cut into patches (`DeepSeekImage.pixels`), normalised by the projector's mean
    /// and deviation. Core Graphics scales the picture (llama.cpp: OpenCV's bicubic), so the values are close to the
    /// reference's, not its bits; a picture already of that size is read as it is.
    package static func patches(_ image: PromptImage, size: (height: Int, width: Int), shape: NemoChonkVisionEncoder.Shape) throws
        -> [Float]
    {
        try DeepSeekImage.pixels(image, canvas: size, place: (0, 0, size.width, size.height), patch: patch) { value, channel in
            (value - shape.mean[channel]) / shape.deviation[channel]
        }
    }
}

/// NemoChonk's vision tower from its projector GGUF (`mmproj-…`, llama.cpp's `pixtral` with Mistral Small 3.1's patch
/// merger): a ViT of RMSNorm blocks with 2-D rotary positions (rows on the first half of each head, columns on the
/// second, adjacent pairs) and gated SiLU feed-forwards over 14-pixel patches, then the merger (2 x 2 patches, one
/// linear map) and a GELU MLP to the language model's width. On the GPU through MPSGraph in float32, as
/// `DeepSeekVisionEncoder`: NUMERIC, not bitwise. The weights (about 3.4 GB) are held only while an encoder lives.
/// One encoder serves one request on one thread.
package final class NemoChonkVisionEncoder {
    /// What the projector's header says: sizes, and the limits the preprocessor works to.
    package struct Shape: Sendable, Equatable {
        package let hidden, heads, depth, intermediate, output: Int
        package let eps: Double, theta: Float
        package let mean, deviation: [Float]
        /// `clip.vision.preproc_image_size`, and whether scaling to it rounds half to even (`bicubic_opencv`) or down.
        package let longestEdge: Int, roundHalfEven: Bool
        /// llama.cpp's default cap: the longest edge's square of merged tokens, at most 46 x 46 (`set_default_max_patches`).
        package var maximumTokens: Int {
            let side = (longestEdge + NemoChonkImage.patch * NemoChonkImage.merge - 1) / (NemoChonkImage.patch * NemoChonkImage.merge)
            return min(side * side, 46 * 46)
        }
        package var headDim: Int { hidden / heads }
        package var patchValues: Int { 3 * NemoChonkImage.patch * NemoChonkImage.patch }
    }
    package let shape: Shape
    private let device: MTLDevice, queue: MTLCommandQueue
    private let weights: [String: (buffer: MTLBuffer, shape: [Int], type: MPSDataType)]
    private let reservation: MemoryLedger.Reservation?, ledger: MemoryLedger?
    private var graphs: [String: (graph: MPSGraph, inputs: [String: MPSGraphTensor], output: MPSGraphTensor)] = [:]

    /// The projector beside a model of width `hidden` (`DeepSeekVisionEncoder.find`'s places), or nil.
    package static func find(beside folder: URL, hidden: Int?) -> GGUFSource? {
        DeepSeekVisionEncoder.find(beside: folder, hidden: hidden) { try shape(of: $0).output }
    }

    /// Every tensor the graph reads and its shape (PyTorch order).
    static func tensors(_ s: Shape) -> [String: [Int]] {
        let merged = s.hidden * NemoChonkImage.merge * NemoChonkImage.merge
        var all: [String: [Int]] = [
            "v.patch_embd.weight": [s.hidden, 3, NemoChonkImage.patch, NemoChonkImage.patch], "v.pre_ln.weight": [s.hidden],
            "mm.input_norm.weight": [s.hidden], "mm.patch_merger.weight": [s.hidden, merged],
            "mm.1.weight": [s.output, s.hidden], "mm.2.weight": [s.output, s.output], "v.token_embd.img_break": [s.output],
        ]
        for block in 0..<s.depth {
            let p = "v.blk.\(block)."
            all[p + "ln1.weight"] = [s.hidden]
            all[p + "ln2.weight"] = [s.hidden]
            for part in ["attn_q", "attn_k", "attn_v", "attn_out"] { all[p + part + ".weight"] = [s.hidden, s.hidden] }
            all[p + "ffn_gate.weight"] = [s.intermediate, s.hidden]
            all[p + "ffn_up.weight"] = [s.intermediate, s.hidden]
            all[p + "ffn_down.weight"] = [s.hidden, s.intermediate]
        }
        return all
    }

    /// The header's sizes; throws for a projector that is not this tower (another projector type, Pixtral's own
    /// without the merger or with biases, another preprocessor), or whose tensors are not BF16 or F32.
    package static func shape(of source: GGUFSource) throws -> Shape {
        func refuse(_ why: String) -> EngineError {
            EngineError("This vision projector is not NemoChonk's (\(why))", code: "model_incompatible")
        }
        guard case .string("pixtral")? = source.metadata["clip.projector_type"] else {
            throw refuse("its projector type is not pixtral")
        }
        func number(_ key: String) throws -> Int {
            guard let value = source.metadata["clip." + key]?.integer, value > 0, value < 1 << 24 else { throw refuse("no clip.\(key)") }
            return Int(value)
        }
        func float(_ key: String, _ fallback: Double) -> Double {
            if case .float(let value)? = source.metadata["clip." + key] { return value }
            return fallback
        }
        func triple(_ key: String) throws -> [Float] {
            guard case .array(let values)? = source.metadata["clip.vision." + key], values.count == 3 else {
                throw refuse("no clip.vision.\(key)")
            }
            return try values.map {
                guard case .float(let value) = $0, value.isFinite, value != 0 else {
                    throw refuse("clip.vision.\(key) is not three numbers")
                }
                return Float(value)
            }
        }
        guard case .bool(true)? = source.metadata["clip.use_silu"] else { throw refuse("its feed-forward is not gated SiLU") }
        var algorithm = ""
        if case .string(let name)? = source.metadata["clip.vision.image_resize_algo"] { algorithm = name }
        let shape = Shape(
            hidden: try number("vision.embedding_length"), heads: try number("vision.attention.head_count"),
            depth: try number("vision.block_count"), intermediate: try number("vision.feed_forward_length"),
            output: try number("vision.projection_dim"), eps: float("vision.attention.layer_norm_epsilon", 1e-5),
            theta: Float(float("rope.freq_base", 10_000)), mean: try triple("image_mean"), deviation: try triple("image_std"),
            longestEdge: try number("vision.preproc_image_size"), roundHalfEven: algorithm == "bicubic_opencv")
        guard try number("vision.patch_size") == NemoChonkImage.patch, try number("vision.spatial_merge_size") == NemoChonkImage.merge,
            shape.hidden % shape.heads == 0, shape.headDim % 4 == 0
        else { throw refuse("its patch or merge size is not 14 and 2") }
        let expected = tensors(shape)
        if let extra = source.tensors.keys.sorted().first(where: { expected[$0] == nil }) { throw refuse("it has \(extra)") }
        for (name, dims) in expected {
            guard let tensor = source.tensors[name] else { throw refuse("it has no \(name)") }
            guard tensor.shape == dims, [0, 30].contains(tensor.type), tensor.length == Int64(dims.reduce(tensor.type == 0 ? 4 : 2, *))
            else {
                throw refuse("\(name) is \(GGUFQuant.name(tensor.type)) \(tensor.shape); the encoder reads BF16 or F32 \(dims)")
            }
        }
        return shape
    }

    package init(source: GGUFSource, ledger: MemoryLedger?) throws {
        shape = try Self.shape(of: source)
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw EngineError("Vision encoder needs a Metal GPU")
        }
        let names = Self.tensors(shape).keys.sorted()
        reservation = try ledger?.reserve(
            bytes: names.reduce(UInt64(0)) { $0 + UInt64(source.tensors[$1]!.length) }, category: "vision-tower")
        self.ledger = ledger
        self.device = device
        self.queue = queue
        var weights: [String: (buffer: MTLBuffer, shape: [Int], type: MPSDataType)] = [:]
        do {
            // As `QwenVisionEncoder.init`: the pool lets the buffers go with the encoder, not with the request's thread.
            var files: [String: ExactFile] = [:]
            try autoreleasepool {
                for name in names {
                    let tensor = source.tensors[name]!
                    guard let buffer = device.makeBuffer(length: Int(tensor.length), options: .storageModeShared) else {
                        throw EngineError("Vision weight allocation failed", code: "insufficient_memory")
                    }
                    let file = try files[tensor.file] ?? ExactFile(url: source.url(tensor.file), bypassCache: false)
                    files[tensor.file] = file
                    try file.read(
                        offset: tensor.offset, into: UnsafeMutableRawBufferPointer(start: buffer.contents(), count: Int(tensor.length)))
                    weights[name] = (buffer, tensor.shape, tensor.type == 0 ? .float32 : .bFloat16)
                }
            }
        } catch {
            if let reservation { try? ledger?.release(reservation) }
            throw error
        }
        self.weights = weights
    }
    deinit { if let reservation { try? ledger?.release(reservation) } }

    /// `patches` of a picture of `rows` x `columns` patches (both even; `NemoChonkImage.patches`); returns the span's
    /// rows, each `shape.output` values: each merged row's tokens, an [IMG_BREAK] row between two rows.
    package func encode(patches: [Float], rows: Int, columns: Int) throws -> [Float] {
        let merge = NemoChonkImage.merge
        let count = rows * columns
        guard count > 0, rows % merge == 0, columns % merge == 0, patches.count == count * shape.patchValues else {
            throw EngineError("Vision patches do not match a \(rows) x \(columns) grid")
        }
        let (gridRows, gridColumns) = (rows / merge, columns / merge)
        let merged: [Float] = autoreleasepool {
            let compiled = graph(rows: rows, columns: columns)
            let (cosines, sines) = Self.rotary(rows: rows, columns: columns, headDim: shape.headDim, theta: shape.theta)
            // Each merged token's 2 x 2 patches, as `ggml_im2col` lays them out (channel outermost).
            var gather = [Int32](repeating: 0, count: count)
            for row in 0..<rows {
                for column in 0..<columns {
                    gather[((row / merge) * gridColumns + column / merge) * merge * merge + (row % merge) * merge + column % merge] =
                        Int32(row * columns + column)
                }
            }
            var feeds: [MPSGraphTensor: MPSGraphTensorData] = [:]
            func data<T>(_ values: [T], _ dims: [Int], _ type: MPSDataType) -> MPSGraphTensorData {
                MPSGraphTensorData(
                    device: MPSGraphDevice(mtlDevice: device), data: values.withUnsafeBytes { Data($0) },
                    shape: dims.map { NSNumber(value: $0) }, dataType: type)
            }
            feeds[compiled.inputs["patches"]!] = data(patches, [count, shape.patchValues], .float32)
            feeds[compiled.inputs["cos"]!] = data(cosines, [count, shape.headDim], .float32)
            feeds[compiled.inputs["sin"]!] = data(sines, [count, shape.headDim], .float32)
            feeds[compiled.inputs["gather"]!] = data(gather, [gather.count], .int32)
            for (name, tensor) in compiled.inputs {
                guard let weight = weights[name] else { continue }
                feeds[tensor] = MPSGraphTensorData(weight.buffer, shape: weight.shape.map { NSNumber(value: $0) }, dataType: weight.type)
            }
            let results = compiled.graph.run(with: queue, feeds: feeds, targetTensors: [compiled.output], targetOperations: nil)
            var output = [Float](repeating: 0, count: gridRows * gridColumns * shape.output)
            output.withUnsafeMutableBytes { results[compiled.output]!.mpsndarray().readBytes($0.baseAddress!, strideBytes: nil) }
            return output
        }
        guard merged.allSatisfy(\.isFinite) else { throw EngineError("The vision tower's output is not finite") }
        let width = shape.output
        let breakRow = weights["v.token_embd.img_break"]!
        let separator = (0..<width).map { i in
            breakRow.type == .float32
                ? breakRow.buffer.contents().load(fromByteOffset: i * 4, as: Float.self)
                : BF16.decode(breakRow.buffer.contents().load(fromByteOffset: i * 2, as: UInt16.self))
        }
        var span: [Float] = []
        span.reserveCapacity(NemoChonkImage.tokens(height: rows * NemoChonkImage.patch, width: columns * NemoChonkImage.patch) * width)
        for row in 0..<gridRows {
            if row > 0 { span += separator }
            span += merged[(row * gridColumns * width)..<((row + 1) * gridColumns * width)]
        }
        return span
    }

    /// `build_rope_2d` (two `ggml_rope_ext` of mode 0, the second scaled by theta^(-2 / headDim)): per patch in reading
    /// order, the first half of the head turns adjacent pairs by the patch's row, the second half by its column.
    static func rotary(rows: Int, columns: Int, headDim: Int, theta: Float) -> (cos: [Float], sin: [Float]) {
        let half = headDim / 2
        let inverse = (0..<(half / 2)).map { pow(theta, -2 * Float($0) / Float(half)) }
        let odd = pow(theta, -2 / Float(headDim))
        var cosines = [Float](repeating: 0, count: rows * columns * headDim)
        var sines = cosines
        for row in 0..<rows {
            for column in 0..<columns {
                let base = (row * columns + column) * headDim
                for pair in 0..<(headDim / 2) {
                    let angle = pair < half / 2 ? Float(row) * inverse[pair] : Float(column) * odd * inverse[pair - half / 2]
                    for d in [base + 2 * pair, base + 2 * pair + 1] {
                        cosines[d] = cos(angle)
                        sines[d] = sin(angle)
                    }
                }
            }
        }
        return (cosines, sines)
    }

    private func graph(rows: Int, columns: Int) -> (graph: MPSGraph, inputs: [String: MPSGraphTensor], output: MPSGraphTensor) {
        let key = "\(rows)x\(columns)"
        if let cached = graphs[key] { return cached }
        let s = shape
        let count = rows * columns
        let merge = NemoChonkImage.merge
        let blocks = count / (merge * merge)
        let graph = MPSGraph()
        var inputs: [String: MPSGraphTensor] = [:]
        func dims(_ shape: [Int]) -> [NSNumber] { shape.map { NSNumber(value: $0) } }
        func input(_ name: String, _ shape: [Int], _ type: MPSDataType) -> MPSGraphTensor {
            if let made = inputs[name] { return made }
            let tensor = graph.placeholder(shape: dims(shape), dataType: type, name: name)
            inputs[name] = tensor
            return tensor
        }
        func weight(_ name: String) -> MPSGraphTensor {
            let stored = input(name, weights[name]!.shape, weights[name]!.type)
            return weights[name]!.type == .float32 ? stored : graph.cast(stored, to: .float32, name: nil)
        }
        func constant(_ value: Double) -> MPSGraphTensor { graph.constant(value, dataType: .float32) }
        /// x [n, in] · W[out, in]^T; the tower has no biases.
        func linear(_ x: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            graph.matrixMultiplication(
                primary: x, secondary: graph.transposeTensor(weight(name + ".weight"), dimension: 0, withDimension: 1, name: nil), name: nil
            )
        }
        func rms(_ x: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            let mean = graph.mean(of: graph.multiplication(x, x, name: nil), axes: [-1], name: nil)
            let scale = graph.reciprocalSquareRoot(graph.addition(mean, constant(s.eps), name: nil), name: nil)
            return graph.multiplication(graph.multiplication(x, scale, name: nil), weight(name + ".weight"), name: nil)
        }
        func silu(_ x: MPSGraphTensor) -> MPSGraphTensor { graph.multiplication(x, graph.sigmoid(with: x, name: nil), name: nil) }
        /// `ggml_gelu`: the tanh approximation.
        func gelu(_ x: MPSGraphTensor) -> MPSGraphTensor {
            let cube = graph.multiplication(graph.multiplication(x, x, name: nil), x, name: nil)
            let inner = graph.multiplication(
                constant(0.7978845608028654), graph.addition(x, graph.multiplication(constant(0.044715), cube, name: nil), name: nil),
                name: nil)
            return graph.multiplication(
                graph.multiplication(constant(0.5), x, name: nil),
                graph.addition(constant(1), graph.tanh(with: inner, name: nil), name: nil),
                name: nil)
        }
        let cosines = graph.reshape(input("cos", [count, s.headDim], .float32), shape: dims([count, 1, s.headDim]), name: nil)
        let sines = graph.reshape(input("sin", [count, s.headDim], .float32), shape: dims([count, 1, s.headDim]), name: nil)
        func rotate(_ t: MPSGraphTensor) -> MPSGraphTensor {
            // Adjacent pairs (x0, x1) -> (-x1, x0).
            let pairs = graph.reshape(t, shape: dims([count, s.heads, s.headDim / 2, 2]), name: nil)
            let first = graph.sliceTensor(pairs, dimension: 3, start: 0, length: 1, name: nil)
            let second = graph.sliceTensor(pairs, dimension: 3, start: 1, length: 1, name: nil)
            let rotated = graph.reshape(
                graph.concatTensors([graph.negative(with: second, name: nil), first], dimension: 3, name: nil),
                shape: dims([count, s.heads, s.headDim]), name: nil)
            return graph.addition(graph.multiplication(t, cosines, name: nil), graph.multiplication(rotated, sines, name: nil), name: nil)
        }
        // The patch embedding is a linear map of the flattened patch (no bias).
        let projection = graph.reshape(weight("v.patch_embd.weight"), shape: dims([s.hidden, s.patchValues]), name: nil)
        var x = graph.matrixMultiplication(
            primary: input("patches", [count, s.patchValues], .float32),
            secondary: graph.transposeTensor(projection, dimension: 0, withDimension: 1, name: nil), name: nil)
        x = rms(x, "v.pre_ln")
        for block in 0..<s.depth {
            let p = "v.blk.\(block)."
            let normed = rms(x, p + "ln1")
            func heads(_ t: MPSGraphTensor) -> MPSGraphTensor { graph.reshape(t, shape: dims([count, s.heads, s.headDim]), name: nil) }
            // [count, heads, dim] -> [heads, count, dim]
            let q = graph.transposeTensor(rotate(heads(linear(normed, p + "attn_q"))), dimension: 0, withDimension: 1, name: nil)
            let k = graph.transposeTensor(rotate(heads(linear(normed, p + "attn_k"))), dimension: 0, withDimension: 1, name: nil)
            let v = graph.transposeTensor(heads(linear(normed, p + "attn_v")), dimension: 0, withDimension: 1, name: nil)
            // In chunks of 1024 queries with the softmax normalised after the value product, as `DeepSeekVisionEncoder`.
            let keys = graph.transposeTensor(k, dimension: 1, withDimension: 2, name: nil)
            let pieces = stride(from: 0, to: count, by: 1024).map { start -> MPSGraphTensor in
                let queries = graph.sliceTensor(q, dimension: 1, start: start, length: min(1024, count - start), name: nil)
                let scores = graph.multiplication(
                    graph.matrixMultiplication(primary: queries, secondary: keys, name: nil),
                    constant(1 / Double(s.headDim).squareRoot()), name: nil)
                let exponentials = graph.exponent(
                    with: graph.subtraction(scores, graph.reductionMaximum(with: scores, axis: -1, name: nil), name: nil), name: nil)
                return graph.division(
                    graph.matrixMultiplication(primary: exponentials, secondary: v, name: nil),
                    graph.reductionSum(with: exponentials, axis: -1, name: nil), name: nil)
            }
            let attended = pieces.count == 1 ? pieces[0] : graph.concatTensors(pieces, dimension: 1, name: nil)
            let joined = graph.reshape(
                graph.transposeTensor(attended, dimension: 0, withDimension: 1, name: nil), shape: dims([count, s.hidden]), name: nil)
            x = graph.addition(x, linear(joined, p + "attn_out"), name: nil)
            let normed2 = rms(x, p + "ln2")
            let gated = graph.multiplication(silu(linear(normed2, p + "ffn_gate")), linear(normed2, p + "ffn_up"), name: nil)
            x = graph.addition(x, linear(gated, p + "ffn_down"), name: nil)
        }
        // The merger: each merged token's four patches, channel outermost, then one linear map; then the GELU MLP.
        let four = graph.gather(
            withUpdatesTensor: rms(x, "mm.input_norm"), indicesTensor: input("gather", [count], .int32), axis: 0, batchDimensions: 0,
            name: nil)
        let unfolded = graph.reshape(
            graph.transposeTensor(
                graph.reshape(four, shape: dims([blocks, merge * merge, s.hidden]), name: nil), dimension: 1, withDimension: 2, name: nil),
            shape: dims([blocks, s.hidden * merge * merge]), name: nil)
        let output = linear(gelu(linear(linear(unfolded, "mm.patch_merger"), "mm.1")), "mm.2")
        let compiled = (graph, inputs, output)
        graphs[key] = compiled
        return compiled
    }
}
