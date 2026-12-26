package enum FastLateMissSkip {
    /// The refusal of a non-exact quality level on a configuration without `fast.allow_opt_in` (code `fast_not_allowed`).
    package static let notAllowed =
        "origami_mode refused: this server runs only exact decode "
        + "(origami config set allow_fast true turns the other quality levels on); the request was not run"
}
