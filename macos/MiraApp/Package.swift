// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MiraApp",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .executable(name: "Mira", targets: ["MiraApp"]),
        .library(name: "MiraCore", targets: ["MiraCore"]),
        .library(name: "MiraAppKit", targets: ["MiraAppKit"]),
    ],
    targets: [
        .target(
            name: "MiraCore",
            path: "Sources/MiraCore"
        ),
        .target(
            name: "MiraAppKit",
            dependencies: ["MiraCore"],
            path: "Sources/MiraAppKit"
        ),
        .executableTarget(
            name: "MiraApp",
            dependencies: ["MiraCore", "MiraAppKit"],
            path: "Sources/MiraApp"
        ),
        .testTarget(
            name: "MiraAppTests",
            dependencies: ["MiraCore", "MiraAppKit"],
            path: "Tests/MiraAppTests"
        ),
    ]
)
