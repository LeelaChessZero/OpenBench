function toggle_tune_mode() {
    var modeEl = document.getElementById('tune_mode');
    if (!modeEl) return;
    var isBayes = modeEl.value === 'BAYES';

    var spsaLeft = document.getElementById('spsa-left-section');
    var spsaRight = document.getElementById('spsa-right-section');
    var bayesLeft = document.getElementById('bayes-left-section');
    var bayesRight = document.getElementById('bayes-right-section');

    if (spsaLeft) spsaLeft.style.display = isBayes ? 'none' : '';
    if (spsaRight) spsaRight.style.display = isBayes ? 'none' : '';
    if (bayesLeft) bayesLeft.style.display = isBayes ? '' : 'none';
    if (bayesRight) bayesRight.style.display = isBayes ? '' : 'none';

    var submitBtn = document.querySelector('input[type="submit"][name="submit"]');
    if (submitBtn) submitBtn.value = isBayes ? 'Create Bayesian Tune' : 'Create SPSA Tune';
}

function toggle_bayes_custom_base() {
    var cb = document.getElementById('bayes_custom_base');
    var fields = document.getElementById('bayes-base-fields');
    if (!cb || !fields) return;
    fields.style.display = cb.checked ? '' : 'none';

    if (cb.checked) {
        var devEngine = document.getElementById('dev_engine');
        var baseEngine = document.getElementById('base_engine');
        if (devEngine && baseEngine && !baseEngine.dataset.initialized) {
            baseEngine.value = devEngine.value;
            if (typeof change_engine === 'function') {
                change_engine(baseEngine.value, 'base', 'TEST');
            }
            baseEngine.dataset.initialized = '1';
        }
    }
}

function update_bayes_param_hint() {
    var ta = document.getElementById('bayes_inputs');
    var hint = document.getElementById('bayes-param-hint');
    if (!ta || !hint) return;

    var lines = ta.value.split('\n').map(function (s) { return s.trim(); }).filter(function (s) {
        return s.length > 0 && s[0] !== '#';
    });
    var n = lines.length;
    if (n > 20) {
        hint.style.color = '#e06c75';
        hint.textContent = n + ' parameters entered — exceeds the 20-parameter limit for Bayesian Optimization.';
    } else if (n > 12) {
        hint.style.color = '#e5c07b';
        hint.textContent = n + ' parameters entered — Gaussian Processes slow down above 12 dimensions (2D matrix defaults to top 6).';
    } else {
        hint.style.color = 'var(--color-font2)';
        hint.innerHTML = n + ' / 20 parameters. Format: <code>name, float|int, min, max [, uniform|log-uniform] [, default]</code> or <code>name, categorical, a|b|c [, default]</code>.';
    }
}
