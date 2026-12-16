class Mometal < Formula
  desc "Zero-dependency C++20/Metal/ANE inference engine for Apple Silicon"
  homepage "https://github.com/tinjakr/mometal"
  url "https://github.com/tinjakr/mometal/releases/download/v1.6.0/mometal-1.6.0-macos-arm64.tar.gz"
  version "1.6.0"
  # Replace sha256 with the output of `python3 scripts/package_release.py` on release upload.
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"
  license "MIT"
  head "https://github.com/tinjakr/mometal.git", branch: "main"

  depends_on macos: :sequoia
  depends_on arch: :arm64
  depends_on "cmake" => :build if build.head?
  depends_on xcode: :build if build.head?

  def install
    if build.head?
      system "cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF", *std_cmake_args
      system "cmake", "--build", "build", "--target", "mometal", "-j#{ENV.make_jobs}"
      system "cmake", "--install", "build"
    else
      bin.install "bin/mometal"
      if (buildpath/"share/mometal/shaders").exist?
        # Install shader sources/headers before companion .metallib files so .metallib mtime >= source mtime.
        Dir["share/mometal/shaders/**/*.{metal,h}"].sort.each do |src|
          rel = Pathname.new(src).relative_path_from(Pathname.new("share/mometal/shaders"))
          (share/"mometal/shaders"/rel.dirname).install src
        end
        (share/"mometal/shaders").install Dir["share/mometal/shaders/*.metallib"].sort
      end
      prefix.install "LICENSE"
      doc.install "README.md", "docs/GUARANTEES.md"
    end
  end

  test do
    assert_match "mometal", shell_output("#{bin}/mometal --version")
    assert_match "\"models\"", shell_output("#{bin}/mometal doctor --json")
  end
end
