const $ = id => document.getElementById(id);
const form = $('form'), panel = $('result'), button = $('submit');
const numeric = ['person_age','person_income','person_emp_length','loan_amnt','loan_int_rate','cb_person_cred_hist_length'];
let frame, version = 0;

const ratio = () => {
  const income = Number(form.person_income.value);
  return income > 0 ? Number(form.loan_amnt.value) / income : 0;
};

function updateRatio() {
  $('ratioText').textContent = (ratio() * 100).toFixed(0) + '%';
  $('ratioBar').style.width = Math.min(ratio() * 100, 100) + '%';
}

function countTo(target) {
  const start = performance.now();
  const step = now => {
    const t = Math.min((now - start) / 1000, 1);
    $('percent').textContent = (target * (1 - (1 - t) ** 3)).toFixed(1) + '%';
    if (t < 1) frame = requestAnimationFrame(step);
  };
  frame = requestAnimationFrame(step);
}

function reset(title, text) {
  cancelAnimationFrame(frame);
  panel.className = '';
  $('percent').textContent = '–';
  $('verdict').textContent = title;
  $('detail').textContent = text;
  Object.assign($('arc').style, { strokeDashoffset: 100, opacity: 0 });
  $('mark').style.opacity = 0;
}

form.addEventListener('input', () => {
  updateRatio();
  version++; // any result still on its way is now out of date
  button.disabled = false;
  button.textContent = 'Check risk';
  reset('No result yet', 'Select “Check risk” to score these details.');
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(form));
  numeric.forEach(key => data[key] = Number(data[key]));
  data.loan_percent_income = Number(ratio().toFixed(2));
  const sent = ++version;

  button.disabled = true;
  button.textContent = 'Checking…';
  reset('Checking risk', 'The first request can take a while if the server is asleep.');
  panel.className = 'loading';

  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data)
    });
    if (!response.ok) throw new Error(response.status);
    const r = await response.json();
    if (sent !== version) return;

    panel.className = r.default_prediction === 1 ? 'risk' : 'safe';
    Object.assign($('arc').style, { strokeDashoffset: 100 - r.default_probability * 100, opacity: 1 });
    $('mark').style.transform = `rotate(${r.threshold * 180}deg)`;
    $('mark').style.opacity = 1;
    $('verdict').textContent = r.Result;
    $('detail').textContent = `Chance of default. High risk starts at ${(r.threshold * 100).toFixed(1)}% (white mark).`;
    countTo(r.default_probability * 100);
  } catch (error) {
    if (sent === version) reset('Couldn’t get a result', `Check the server logs, then try again. (Error: ${error.message})`);
  } finally {
    if (sent === version) {
      button.disabled = false;
      button.textContent = 'Check risk';
    }
  }
});

updateRatio();
