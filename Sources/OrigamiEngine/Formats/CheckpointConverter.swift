import Foundation

/// FP8 safetensors values, for the GLM converter (`FamilyConverter`).
package enum CheckpointConverter {
    /// E4M3 (FP8 without infinities, NaN at S.1111.111) as floats.
    package static let e4m3: [Float] = (0..<256).map { byte in
        let sign: Float = byte & 0x80 == 0 ? 1 : -1
        let exponent = (byte >> 3) & 0xF
        let mantissa = Float(byte & 7)
        if exponent == 0xF && byte & 7 == 7 { return .nan }
        return sign
            * (exponent == 0 ? mantissa / 8 * 0x1p-6 : (1 + mantissa / 8) * Float(sign: .plus, exponent: Int(exponent) - 7, significand: 1))
    }
    /// FP8 rows `rows` of a [_, columns] tensor times their block scales (`scales`, row-major over blocks of `block`).
    package static func decodeFP8(
        _ source: UnsafeRawPointer, rows: Range<Int>, columns: Int, scales: [Float], block: [Int], into values: inout [Float]
    ) {
        let blocksPerRow = (columns + block[1] - 1) / block[1]
        for (local, row) in rows.enumerated() {
            let scaleRow = row / block[0] * blocksPerRow
            for column in 0..<columns {
                values[local * columns + column] =
                    e4m3[Int(source.load(fromByteOffset: local * columns + column, as: UInt8.self))]
                    * scales[scaleRow + column / block[1]]
            }
        }
    }
}
