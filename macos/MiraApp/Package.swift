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
    ],
    targets: [
        .target(
            name: "MiraCore",
            path: "Sources/MiraCore"
        ),
        .executableTarget(
            name: "MiraApp",
            dependencies: ["MiraCore"],
            path: "Sources/MiraApp"
        ),
        .testTarget(
            name: "MiraAppTests",
            dependencies: ["MiraCore"],
            path: "Tests/MiraAppTests"
        ),
    ]
)
