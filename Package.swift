// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LookAtMyQuantQwen4",
    platforms: [
        .iOS(.v18),
        .macOS(.v15),
    ],
    products: [
        .library(
            name: "LookAtMyQuantQwen4",
            targets: ["LookAtMyQuantQwen4"]
        ),
        .executable(
            name: "lamq-qwen4-swift",
            targets: ["lamq-qwen4-swift"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.32.0"),
    ],
    targets: [
        .target(
            name: "LookAtMyQuantQwen4",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5),
            ]
        ),
        .executableTarget(
            name: "lamq-qwen4-swift",
            dependencies: [
                "LookAtMyQuantQwen4",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5),
            ]
        ),
        .testTarget(
            name: "LookAtMyQuantQwen4Tests",
            dependencies: [
                "LookAtMyQuantQwen4",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            swiftSettings: [
                .swiftLanguageMode(.v5),
            ]
        ),
    ]
)
