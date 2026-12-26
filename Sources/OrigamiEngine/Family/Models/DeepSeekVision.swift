import CoreGraphics
import Foundation
import ImageIO
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

/// How DeepSeek-V4.1-Flash sees an image, after `inference/image_processor.py` of the model's repository (MIT) and
/// llama.cpp's port of it (`mtmd_image_preprocessor_deepseek41v`): the picture is fitted on a grey canvas whose sides
/// are multiples of the 14-pixel patch, and the language model reads
///
///     START, then per row of the 3 x 3-merged grid its tokens and a NEWLINE, then END
///
/// as embeddings in place of token rows. Every position of that span is the same token to the model's tokenizer, so
/// Origami gives a span one id of its own above the vocabulary, made from the image's digest (`token`): prompts,
/// saved states and the live conversation then tell two images apart by their tokens alone, and Engram, which maps
/// an id outside its table to no n-gram, leaves them out as the reference does.
package enum DeepSeekImage {
    package static let patch = 14, merge = 3
    /// The tokenizer's spelling of the image token (id 129264 in the released vocabulary).
    package static let marker = "<｜deepseek_image｜>"

    /// The span's token: above the vocabulary, 40 bits of the image's sha256.
    package static func token(vocabulary: Int, digest: String) -> Int {
        vocabulary + 1 + Int(digest.prefix(10), radix: 16)!
    }
    /// Tokens of a span for a canvas of `height` x `width` pixels.
    package static func tokens(height: Int, width: Int) -> Int {
        let (rows, columns) = grid(height: height, width: width)
        return rows * (columns + 1) + 2
    }
    /// The merged grid the language model sees.
    package static func grid(height: Int, width: Int) -> (rows: Int, columns: Int) {
        ((height / patch + merge - 1) / merge, (width / patch + merge - 1) / merge)
    }

    /// `plan_image_grid`: the canvas for an image of this size, in pixels. A small image is scaled up to
    /// `minimumPixels`; one whose span would pass `maximumTokens` is scaled down, its shape kept.
    package static func canvas(height: Int, width: Int, maximumTokens: Int, minimumPixels: Int) throws -> (height: Int, width: Int) {
        guard height > 0, width > 0, maximumTokens >= 6 else { throw EngineError("Image is empty") }
        var (h, w) = (height, width)
        if w * h < minimumPixels {
            let ratio = (Double(minimumPixels) / Double(w * h)).squareRoot()
            w = Int(Double(w) * ratio)
            h = Int(Double(h) * ratio)
        }
        var best = ((h + patch - 1) / patch * patch, (w + patch - 1) / patch * patch)
        if tokens(height: best.0, width: best.1) > maximumTokens {
            let ratio = Double(h) / Double(w)
            let widest = ((Double(maximumTokens - 2) / ratio + 0.25).squareRoot() - 0.5)
            let tallest = widest * ratio
            let cell = patch * merge
            if widest < 1 {
                best = ((maximumTokens - 2) / 2 * cell, cell)
            } else if tallest < 1 {
                best = (cell, (maximumTokens - 3) * cell)
            } else {
                let beta = min(widest.rounded(.down) * Double(cell) / Double(w), tallest.rounded(.down) * Double(cell) / Double(h))
                best = (
                    Int((Double(h) * beta / Double(patch)).rounded(.down)) * patch,
                    Int((Double(w) * beta / Double(patch)).rounded(.down)) * patch
                )
            }
            guard best.0 >= patch, best.1 >= patch, tokens(height: best.0, width: best.1) <= maximumTokens else {
                throw EngineError("The image does not fit \(maximumTokens) tokens")
            }
        }
        return best
    }

    /// Where the picture goes on a canvas (PIL's `ImageOps.pad`: scaled to fit, centred; Python rounds half to even).
    package static func placement(height: Int, width: Int, canvas: (height: Int, width: Int)) -> (x: Int, y: Int, width: Int, height: Int) {
        func round(_ x: Double) -> Int { Int(x.rounded(.toNearestOrEven)) }
        var (newWidth, newHeight) = (canvas.width, canvas.height)
        // Compared as the reference compares them: two float ratios.
        let image = Double(width) / Double(height)
        let target = Double(canvas.width) / Double(canvas.height)
        if image > target {
            newHeight = max(1, round(Double(height) / Double(width) * Double(canvas.width)))
        } else if image < target {
            newWidth = max(1, round(Double(width) / Double(height) * Double(canvas.height)))
        }
        return (round(Double(canvas.width - newWidth) * 0.5), round(Double(canvas.height - newHeight) * 0.5), newWidth, newHeight)
    }

    /// The canvas cut into patches: (height / 14) x (width / 14) patches in reading order, each 3 x 14 x 14 values
    /// (channel, row, column) in [-1, 1] rounded to bf16 as the reference feeds them. Core Graphics scales the picture
    /// (the reference uses PIL's bicubic), so the values are close to the reference's, not its bits.
    package static func patches(_ image: PromptImage, canvas: (height: Int, width: Int)) throws -> [Float] {
        try pixels(image, canvas: canvas, place: placement(height: image.height, width: image.width, canvas: canvas), patch: patch) {
            value, _ in BF16.decode(BF16.encode((value - 0.5) / 0.5))
        }
    }

    /// The picture drawn at `place` on a grey canvas, cut into `patch`-pixel patches in reading order, each 3 x patch x
    /// patch values (channel, row, column): `value` of each pixel's channel in [0, 1] and the channel's index.
    package static func pixels(
        _ image: PromptImage, canvas: (height: Int, width: Int), place: (x: Int, y: Int, width: Int, height: Int), patch: Int,
        value: (Float, Int) -> Float
    ) throws -> [Float] {
        let (source, _, _) = try PromptImage.source(image.data)
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: max(place.width, place.height),
        ]
        guard let picture = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary),
            let context = CGContext(
                data: nil, width: canvas.width, height: canvas.height, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else {
            throw EngineError("Unreadable image; send PNG, JPEG, HEIC, GIF, WebP or TIFF")
        }
        let grey = CGFloat(127) / 255
        context.setFillColor(red: grey, green: grey, blue: grey, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: canvas.width, height: canvas.height))
        context.interpolationQuality = .high
        // Core Graphics counts rows from the bottom.
        context.draw(picture, in: CGRect(x: place.x, y: canvas.height - place.y - place.height, width: place.width, height: place.height))
        let pixels = context.data!.assumingMemoryBound(to: UInt8.self)
        let stride = context.bytesPerRow
        let (rows, columns) = (canvas.height / patch, canvas.width / patch)
        var values = [Float](repeating: 0, count: rows * columns * 3 * patch * patch)
        var index = 0
        for row in 0..<rows {
            for column in 0..<columns {
                for channel in 0..<3 {
                    for y in 0..<patch {
                        for x in 0..<patch {
                            values[index] = value(
                                Float(pixels[(row * patch + y) * stride + (column * patch + x) * 4 + channel]) / 255, channel)
                            index += 1
                        }
                    }
                }
            }
        }
        return values
    }
}

/// DeepSeek-V4.1-Flash's vision tower from its projector GGUF (`mmproj-…`, llama.cpp's `deepseek41v`): a ViT of
/// RMSNorm blocks with 2-D rotary positions and gated SiLU feed-forwards over 14-pixel patches, then the aligner
/// (3 x 3 patches merged, two linear layers) to the language model's width, after `inference/vision.py` of the
/// model's repository. On the GPU through MPSGraph in float32, as `QwenVisionEncoder`: NUMERIC, not bitwise. The
/// weights (about 1 GB) are held only while an encoder lives. One encoder serves one request on one thread.
package final class DeepSeekVisionEncoder {
    /// What the projector's header says: sizes, and the limits the preprocessor works to.
    package struct Shape: Sendable, Equatable {
        package let hidden, heads, depth, intermediate, output: Int
        package let minimumPixels: Int
        package let eps: Double
        /// `max_image_tokens` of the model's config (the converter writes no key for it and refuses any other value).
        package let maximumTokens = 1024
        package var headDim: Int { hidden / heads }
        package var patchValues: Int { 3 * DeepSeekImage.patch * DeepSeekImage.patch }
    }
    package let shape: Shape
    private let device: MTLDevice, queue: MTLCommandQueue
    private let weights: [String: (buffer: MTLBuffer, shape: [Int], type: MPSDataType)]
    private let reservation: MemoryLedger.Reservation?, ledger: MemoryLedger?
    private var graphs: [String: (graph: MPSGraph, inputs: [String: MPSGraphTensor], output: MPSGraphTensor)] = [:]

    /// The projector for a model of width `hidden` whose files are in `folder`: a `mmproj*.gguf` there or one folder
    /// up (builds keep one projector beside their quantization folders) that is this tower; nil when there is none.
    /// `hidden` nil: of any width (a listing, which does not open the model).
    /// `output`: the width a projector of another tower writes (NemoChonk's: `NemoChonkVisionEncoder.shape`); throws for
    /// a projector that is not that tower.
    package static func find(
        beside folder: URL, hidden: Int?, output: (GGUFSource) throws -> Int = { try shape(of: $0).output }
    ) -> GGUFSource? {
        for place in [folder, folder.deletingLastPathComponent()] {
            let names = ((try? FileManager.default.contentsOfDirectory(atPath: place.path)) ?? []).sorted()
            for name in names where name.lowercased().hasPrefix("mmproj") && name.hasSuffix(".gguf") {
                if let source = try? open(place.appendingPathComponent(name)), let width = try? output(source),
                    hidden == nil || width == hidden
                {
                    return source
                }
            }
        }
        return nil
    }

    /// A projector file as a source (`GGUFSource.init(_:)` reads language models and passes projectors over).
    package static func open(_ url: URL) throws -> GGUFSource {
        try GGUFSource(folder: url.deletingLastPathComponent(), parts: [(url.lastPathComponent, try LocalBytes(url))])
    }

    /// Every tensor the graph reads and its shape (PyTorch order).
    static func tensors(_ s: Shape) -> [String: [Int]] {
        var all: [String: [Int]] = [
            "v.patch_embd.weight": [s.hidden, 3, DeepSeekImage.patch, DeepSeekImage.patch], "v.patch_embd.bias": [s.hidden],
            "v.post_ln.weight": [s.hidden], "v.token_embd.img_start": [s.output], "v.token_embd.img_end": [s.output],
            "v.image_newline": [s.output],
            "mm.1.weight": [s.output, s.hidden * DeepSeekImage.merge * DeepSeekImage.merge], "mm.1.bias": [s.output],
            "mm.2.weight": [s.output, s.output], "mm.2.bias": [s.output],
        ]
        for block in 0..<s.depth {
            let p = "v.blk.\(block)."
            all[p + "ln1.weight"] = [s.hidden]
            all[p + "ln2.weight"] = [s.hidden]
            all[p + "attn_qkv.weight"] = [3 * s.hidden, s.hidden]
            all[p + "attn_qkv.bias"] = [3 * s.hidden]
            all[p + "attn_out.weight"] = [s.hidden, s.hidden]
            all[p + "attn_out.bias"] = [s.hidden]
            all[p + "ffn_gate.weight"] = [s.intermediate, s.hidden]
            all[p + "ffn_up.weight"] = [s.intermediate, s.hidden]
            all[p + "ffn_down.weight"] = [s.hidden, s.intermediate]
        }
        return all
    }

    /// The header's sizes; throws for a projector that is not this tower, or whose tensors the graph cannot read as
    /// stored (BF16 or F32: a quantized projector is refused, not decoded).
    package static func shape(of source: GGUFSource) throws -> Shape {
        func refuse(_ why: String) -> EngineError {
            EngineError("This vision projector is not DeepSeek-V4.1-Flash's (\(why))", code: "model_incompatible")
        }
        guard case .string("deepseek41v")? = source.metadata["clip.projector_type"] else {
            throw refuse("its projector type is not deepseek41v")
        }
        func number(_ key: String) throws -> Int {
            guard let value = source.metadata["clip." + key]?.integer, value > 0, value < 1 << 24 else { throw refuse("no clip.\(key)") }
            return Int(value)
        }
        var eps = 1e-6
        if case .float(let value)? = source.metadata["clip.vision.attention.layer_norm_epsilon"] { eps = value }
        let shape = Shape(
            hidden: try number("vision.embedding_length"), heads: try number("vision.attention.head_count"),
            depth: try number("vision.block_count"), intermediate: try number("vision.feed_forward_length"),
            output: try number("vision.projection_dim"), minimumPixels: Int(source.metadata["clip.vision.image_min_pixels"]?.integer ?? 0),
            eps: eps)
        guard try number("vision.patch_size") == DeepSeekImage.patch, try number("vision.projector.scale_factor") == DeepSeekImage.merge,
            shape.hidden % shape.heads == 0, shape.headDim % 4 == 0
        else { throw refuse("its patch or merge size is not 14 and 3") }
        for (name, expected) in tensors(shape) {
            guard let tensor = source.tensors[name] else { throw refuse("it has no \(name)") }
            guard tensor.shape == expected, [0, 30].contains(tensor.type),
                tensor.length == Int64(expected.reduce(tensor.type == 0 ? 4 : 2, *))
            else {
                throw refuse("\(name) is \(GGUFQuant.name(tensor.type)) \(tensor.shape); the encoder reads BF16 or F32 \(expected)")
            }
        }
        return shape
    }

    package static func weightBytes(_ source: GGUFSource) -> UInt64 { source.tensors.values.reduce(0) { $0 + UInt64($1.length) } }
    /// A bound on the graph's float32 activations, as `QwenVisionEncoder.workingBytes` (the towers are alike).
    package static func workingBytes(patches: Int) -> UInt64 { QwenVisionEncoder.workingBytes(patches: patches) }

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

    /// `patches` of a canvas of `rows` x `columns` patches (`DeepSeekImage.patches`); returns the span's rows, each
    /// `shape.output` values: START, each merged row's tokens and a NEWLINE, END.
    package func encode(patches: [Float], rows: Int, columns: Int) throws -> [Float] {
        let count = rows * columns
        guard count > 0, patches.count == count * shape.patchValues else {
            throw EngineError("Vision patches do not match a \(rows) x \(columns) grid")
        }
        let merge = DeepSeekImage.merge
        let (gridRows, gridColumns) = ((rows + merge - 1) / merge, (columns + merge - 1) / merge)
        let merged: [Float] = autoreleasepool {
            let compiled = graph(rows: rows, columns: columns)
            let (cosines, sines) = Self.rotary(rows: rows, columns: columns, headDim: shape.headDim)
            // `F.unfold` after zero padding: each merged token's 3 x 3 patches, a missing one read from the zero row.
            var gather = [Int32](repeating: Int32(count), count: gridRows * gridColumns * merge * merge)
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
                    shape: dims.map { NSNumber(value: $0) },
                    dataType: type)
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
        var span: [Float] = []
        span.reserveCapacity((gridRows * (gridColumns + 1) + 2) * width)
        span += sentinel("v.token_embd.img_start")
        let newline = sentinel("v.image_newline")
        for row in 0..<gridRows {
            span += merged[(row * gridColumns * width)..<((row + 1) * gridColumns * width)]
            span += newline
        }
        span += sentinel("v.token_embd.img_end")
        return span
    }

    private func sentinel(_ name: String) -> [Float] {
        let weight = weights[name]!
        return (0..<shape.output).map { i in
            weight.type == .float32
                ? weight.buffer.contents().load(fromByteOffset: i * 4, as: Float.self)
                : BF16.decode(weight.buffer.contents().load(fromByteOffset: i * 2, as: UInt16.self))
        }
    }

    /// `get_vision_cos_sin`: per patch in reading order, head_dim / 4 row frequencies then as many column ones, the
    /// same again for the second half of the head (which `apply_rotary` pairs with the first).
    static func rotary(rows: Int, columns: Int, headDim: Int, theta: Float = 10_000) -> (cos: [Float], sin: [Float]) {
        let quarter = headDim / 4
        let inverse = (0..<quarter).map { 1 / pow(theta, Float(2 * $0) / Float(headDim / 2)) }
        var cosines = [Float](repeating: 0, count: rows * columns * headDim)
        var sines = cosines
        for row in 0..<rows {
            for column in 0..<columns {
                let base = (row * columns + column) * headDim
                for k in 0..<(headDim / 2) {
                    let angle = k < quarter ? Float(row) * inverse[k] : Float(column) * inverse[k - quarter]
                    cosines[base + k] = cos(angle)
                    cosines[base + k + headDim / 2] = cos(angle)
                    sines[base + k] = sin(angle)
                    sines[base + k + headDim / 2] = sin(angle)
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
        let merge = DeepSeekImage.merge
        let blocks = ((rows + merge - 1) / merge) * ((columns + merge - 1) / merge)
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
        /// x [n, in] · W[out, in]^T (+ b)
        func linear(_ x: MPSGraphTensor, _ name: String, bias: Bool = true) -> MPSGraphTensor {
            let w = graph.transposeTensor(weight(name + ".weight"), dimension: 0, withDimension: 1, name: nil)
            let product = graph.matrixMultiplication(primary: x, secondary: w, name: nil)
            return bias ? graph.addition(product, weight(name + ".bias"), name: nil) : product
        }
        func rms(_ x: MPSGraphTensor, _ name: String) -> MPSGraphTensor {
            let mean = graph.mean(of: graph.multiplication(x, x, name: nil), axes: [-1], name: nil)
            let scale = graph.reciprocalSquareRoot(graph.addition(mean, constant(s.eps), name: nil), name: nil)
            return graph.multiplication(graph.multiplication(x, scale, name: nil), weight(name + ".weight"), name: nil)
        }
        func silu(_ x: MPSGraphTensor) -> MPSGraphTensor { graph.multiplication(x, graph.sigmoid(with: x, name: nil), name: nil) }
        func geluErf(_ x: MPSGraphTensor) -> MPSGraphTensor {
            let erf = graph.erf(with: graph.multiplication(x, constant(0.7071067811865476), name: nil), name: nil)
            return graph.multiplication(
                graph.multiplication(constant(0.5), x, name: nil), graph.addition(constant(1), erf, name: nil), name: nil)
        }
        let cosines = graph.reshape(input("cos", [count, s.headDim], .float32), shape: dims([count, 1, s.headDim]), name: nil)
        let sines = graph.reshape(input("sin", [count, s.headDim], .float32), shape: dims([count, 1, s.headDim]), name: nil)
        func rotate(_ t: MPSGraphTensor) -> MPSGraphTensor {
            let half = s.headDim / 2
            let first = graph.sliceTensor(t, dimension: 2, start: 0, length: half, name: nil)
            let second = graph.sliceTensor(t, dimension: 2, start: half, length: half, name: nil)
            let rotated = graph.concatTensors([graph.negative(with: second, name: nil), first], dimension: 2, name: nil)
            return graph.addition(graph.multiplication(t, cosines, name: nil), graph.multiplication(rotated, sines, name: nil), name: nil)
        }
        // The patch embedding is a linear map of the flattened patch.
        let projection = graph.reshape(weight("v.patch_embd.weight"), shape: dims([s.hidden, s.patchValues]), name: nil)
        var x = graph.addition(
            graph.matrixMultiplication(
                primary: input("patches", [count, s.patchValues], .float32),
                secondary: graph.transposeTensor(projection, dimension: 0, withDimension: 1, name: nil), name: nil),
            weight("v.patch_embd.bias"), name: nil)
        for block in 0..<s.depth {
            let p = "v.blk.\(block)."
            let qkv = linear(rms(x, p + "ln1"), p + "attn_qkv")
            func part(_ i: Int) -> MPSGraphTensor {
                graph.reshape(
                    graph.sliceTensor(qkv, dimension: 1, start: i * s.hidden, length: s.hidden, name: nil),
                    shape: dims([count, s.heads, s.headDim]), name: nil)
            }
            // [count, heads, dim] -> [heads, count, dim]
            let q = graph.transposeTensor(rotate(part(0)), dimension: 0, withDimension: 1, name: nil)
            let k = graph.transposeTensor(rotate(part(1)), dimension: 0, withDimension: 1, name: nil)
            let v = graph.transposeTensor(part(2), dimension: 0, withDimension: 1, name: nil)
            // In chunks of 1024 queries with the softmax normalised after the value product, for `QwenVisionEncoder`'s
            // reasons: the score matrix's size, and MPSGraph's fused attention kernel that fails to compile.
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
            let normed = rms(x, p + "ln2")
            let gated = graph.multiplication(
                silu(linear(normed, p + "ffn_gate", bias: false)), linear(normed, p + "ffn_up", bias: false), name: nil)
            x = graph.addition(x, linear(gated, p + "ffn_down", bias: false), name: nil)
        }
        x = rms(x, "v.post_ln")
        // The aligner: a zero row stands for patches past the grid's edge; each merged token gathers its nine patches,
        // laid out as `F.unfold` lays them (channel outermost).
        let padded = graph.concatTensors([x, graph.constant(0, shape: dims([1, s.hidden]), dataType: .float32)], dimension: 0, name: nil)
        let nine = graph.gather(
            withUpdatesTensor: padded, indicesTensor: input("gather", [blocks * merge * merge], .int32), axis: 0, batchDimensions: 0,
            name: nil)
        let unfolded = graph.reshape(
            graph.transposeTensor(
                graph.reshape(nine, shape: dims([blocks, merge * merge, s.hidden]), name: nil), dimension: 1, withDimension: 2, name: nil),
            shape: dims([blocks, s.hidden * merge * merge]), name: nil)
        let output = linear(geluErf(linear(unfolded, "mm.1")), "mm.2")
        let compiled = (graph, inputs, output)
        graphs[key] = compiled
        return compiled
    }
}
