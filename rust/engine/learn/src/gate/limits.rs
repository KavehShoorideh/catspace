//! PLAN 80 (SYSTEM_SPEC 9, "The gate and the ledger of the sleep", LIMITS; SYSTEM_SPEC 11, every numbered limit a named variable in one file of its crate; ledger rows
//! 87, 118). THE ONE LIMITS FILE OF THE GATE. Every number of the gate is a named field HERE with one line saying what it bounds; none is written bare in a body. A
//! limit stays a debt against the rule of principled limits: this file makes each visible, it does not justify any.

/// The limits of one judging. A builder adds the fields of its piece under its own heading.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// the seed handed to the measure
    pub seed: u64,

    // -------------------------------------------------------------------------------------------------------------------------- piece F: the check `gain`
    /// THE RATE OF FALSE KEEPS the stream of candidates judged against one choosing set is held to: the level (alpha) of e-LOND, which bounds the expected share
    /// of false keeps among the kept at every place of the stream, under any dependence between the candidates (Xu and Ramdas, arXiv 2311.06412, eq. 11 and
    /// theorem 1). 0.05 is the conventional default (the paper's own figure 3). INVENTED UNTIL KAVEH SETS IT.
    pub gain_false_keep_rate: f64,
    /// the cap c of the bet on one counting unit: the bet on an observation in [0, 1] whose mean under the null is m is at most c / m (Waudby-Smith and Ramdas,
    /// arXiv 2010.09686, appendix B.3, aGRAPA, "for some truncation level c <= 1"; 1 is the default `trunc_scale` of its authors' own code of this bet,
    /// `lambda_aKelly` in the package confseq). It bounds the most one unit can multiply the wealth by: 1 + c.
    pub gain_bet_cap: f64,
    /// the prior mean of the running mean the bet is made from, on the scale [0, 1] (arXiv 2010.09686, eq. 15: mu_hat_t = (1/2 + sum X_i) / (t + 1); confseq
    /// `prior_mean`); 1/2 is the mean of the null, so the first bet is nothing
    pub gain_prior_mean: f64,
    /// the prior variance of the running variance the bet is made from (arXiv 2010.09686, eq. 15: sigma_hat_t^2 = (1/4 + sum (X_i - mu_hat_i)^2) / (t + 1);
    /// confseq `prior_variance`); 1/4 is the largest variance a variable in [0, 1] can have
    pub gain_prior_variance: f64,
    /// how many made-up observations the two priors above weigh (arXiv 2010.09686, eq. 15, the 1 in t + 1; confseq `fake_obs`)
    pub gain_prior_weight: f64,
    /// PLAN 82 part A: how many counting units the check asks the measure for first; after each part twice as many. 0: all at once (as before the plan).
    /// INVENTED for an experiment on a branch.
    pub gain_first_units: u64,
    /// PLAN 82 part A: the most counting units read for one candidate before it is left not decided (or refused for no gain on what was read). 0: the whole
    /// choosing set. INVENTED for an experiment on a branch; it is what one candidate may cost.
    pub gain_budget_units: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { seed: 0, gain_false_keep_rate: 0.05, gain_bet_cap: 1.0, gain_prior_mean: 0.5, gain_prior_variance: 0.25, gain_prior_weight: 1.0, gain_first_units: 0, gain_budget_units: 0 }
    }
}
