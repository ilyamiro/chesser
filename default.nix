{ pkgs ? import <nixpkgs> { } }:

let
  inherit (pkgs) lib;

  # Only what the builds need: skips ./data (an external-disk symlink), outputs and build dirs.
  nativeSrc = lib.fileset.toSource {
    root = ./native;
    fileset = lib.fileset.unions [ ./native/Cargo.toml ./native/Cargo.lock ./native/src ];
  };

  pythonSrc = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./pyproject.toml
      ./README.md
      ./LICENSE
      ./chesser
    ];
  };

  # chesser-indexer and chesser-play
  native = pkgs.rustPlatform.buildRustPackage {
    pname = "chesser-native";
    version = "0.1.0";
    src = nativeSrc;
    cargoLock.lockFile = ./native/Cargo.lock;
    nativeBuildInputs = [ pkgs.pkg-config ];
    buildInputs = [ pkgs.zstd ];
    meta.license = lib.licenses.agpl3Plus;
  };
in
pkgs.python3Packages.buildPythonApplication {
  pname = "chesser";
  version = "0.1.0";
  pyproject = true;
  src = pythonSrc;

  build-system = [ pkgs.python3Packages.setuptools ];
  dependencies = with pkgs.python3Packages; [ numpy pillow chess cairosvg ];

  nativeBuildInputs = [ pkgs.makeWrapper ];

  # The search kernel (match.c) is compiled with `cc` on first use, so the wrapper
  # provides a compiler, libzstd, and the native tools on PATH.
  postFixup = ''
    wrapProgram $out/bin/chesser \
      --prefix PATH : ${lib.makeBinPath [ native pkgs.gcc ]} \
      --prefix LIBRARY_PATH : ${lib.makeLibraryPath [ pkgs.zstd ]} \
      --prefix C_INCLUDE_PATH : ${lib.makeSearchPath "include" [ pkgs.zstd.dev ]} \
      --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath [ pkgs.zstd ]}
  '';

  doCheck = false;
  pythonImportsCheck = [ "chesser" ];

  passthru = { inherit native; };

  meta = {
    description = "Turn images into grids of legal chess positions, optionally taken from real Lichess games";
    license = lib.licenses.agpl3Plus;
    mainProgram = "chesser";
    platforms = [ "x86_64-linux" ];
  };
}
