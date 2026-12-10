# Homebrew formula: builds Origami from a release's source (no binary, no certificate). See docs/guide.md#install.
class Origami < Formula
  desc "SSD-streaming inference server for large mixture-of-experts models on Apple Silicon"
  homepage "https://github.com/janji/origami"
  url "https://github.com/janji/origami/archive/refs/tags/v3.3.4.1.tar.gz"
  sha256 "677f7026a217594675d3157646b5e2e095b1926b7d086d92547ef16a977945a1"
  license "Apache-2.0"

  depends_on arch: :arm64
  depends_on macos: :sequoia

  def install
    # The release build needs the macOS 26 SDK (the Command Line Tools or Xcode 26).
    odie "Origami builds with the macOS 26 SDK: install the Command Line Tools 26 or Xcode 26" if MacOS.sdk.nil? || MacOS.sdk.version < "26"
    # Homebrew's build sandbox has no room for SwiftPM's own.
    system "swift", "build", "--disable-sandbox", "-c", "release", "--product", "origami"
    # What `origami service install` makes the login item's program, so an upgrade asks for no drive access again
    # (releases from 3.3.5 build it).
    if File.read("Package.swift").include?("origami-launcher")
      system "swift", "build", "--disable-sandbox", "-c", "release", "--product", "origami-launcher"
      libexec.install ".build/release/origami-launcher"
    end
    libexec.install ".build/release/origami", Dir[".build/release/*.bundle"]
    # A script, not a link: the program finds its resource bundles in the folder it is started from.
    bin.write_exec_script libexec/"origami"
  end

  def caveats
    <<~EOS
      Set up a model and start the server:
        origami setup
        origami serve
      Upgrade with `brew upgrade origami`, then restart the server.
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/origami --version")
  end
end
