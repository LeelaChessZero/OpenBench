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

function update_bayes_pairing_hint() {
    var sel = document.getElementById('bayes_pairing_mode');
    var hint = document.getElementById('bayes-pairing-hint');
    if (!sel || !hint) return;
    hint.style.display = sel.value === 'PAIRED_4GAME' ? '' : 'none';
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
