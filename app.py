from flask import Flask, request, redirect, url_for
import pandas as pd
import joblib
import io
import base64
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import csv

# Ensure storage for uploaded datasets
DATA_DIR = 'datasets'
os.makedirs(DATA_DIR, exist_ok=True)

# Load model and preprocessing files
model = joblib.load('model.pkl')
imputer = joblib.load('imputer.pkl')
columns = joblib.load('columns.pkl')
RESULTS_LOG = os.path.join(DATA_DIR, 'predictions_log.csv')

app = Flask(__name__)

# ----------------------------
# Defaults from imputer or dataset
# ----------------------------

def get_default_values():
    defaults = {}
    try:
        stats = getattr(imputer, 'statistics_', None)
        if stats is not None and len(stats) == len(columns):
            for i, col in enumerate(columns):
                val = stats[i]
                try:
                    defaults[col] = round(float(val), 4) if val is not None else 0.0
                except Exception:
                    defaults[col] = 0.0
    except Exception:
        pass

    if not defaults:
        try:
            df = pd.read_csv('balanced_weather_data.csv')
            for col in columns:
                if col in df.columns:
                    defaults[col] = round(float(df[col].dropna().mean()), 4)
        except Exception:
            for col in columns:
                defaults[col] = 0.0
    return defaults

DEFAULTS = get_default_values()

# ----------------------------
# Helpers + Theme
# ----------------------------

def theme_styles():
    return '''
    :root { --primary:#3B82F6; --primary-600:#2563EB; --primary-50:#EFF6FF; --bg1:#F8FAFC; --bg2:#FFFFFF; --text:#0F172A; --muted:#475569; --card:#FFFFFF; --border:#E5E7EB; }
    *{box-sizing:border-box} body { margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial; background: var(--bg2); color: var(--text); }
    a { color: var(--primary); }
    /* Left sidebar */
    .sidebar { position:fixed; top:0; left:0; height:100vh; width:240px; background: linear-gradient(180deg, #EBF5FF 0%, #FFFFFF 100%); border-right:1px solid var(--border); padding:16px 12px; box-shadow: 8px 0 24px rgba(59,130,246,0.10); }
    .brand { font-weight:700; color: var(--primary); letter-spacing:0.5px; }
    .nav-links a { display:block; margin:6px 0; text-decoration:none; color: var(--text); padding:10px 12px; border-radius:10px; border:1px solid transparent; box-shadow: 0 4px 10px rgba(59,130,246,0.08); }
    .nav-links a:hover { background: rgba(59,130,246,0.14); border:1px solid rgba(59,130,246,0.28); transform: translateY(-1px); }
    .nav-links a.active { background: rgba(59,130,246,0.18); border:1px solid rgba(59,130,246,0.35); color: var(--primary-600); }
    .card:hover { transform: translateY(-3px); box-shadow: 0 16px 28px rgba(59,130,246,0.22), 0 4px 8px rgba(59,130,246,0.12); }
    .table tr:hover td { background: #F0F6FF; }
    .container { max-width: 1100px; margin: 0 auto; padding: 24px; margin-left: 260px; }
    .card { background: linear-gradient(180deg,#FFFFFF 0%, #F7FBFF 100%); border: 1px solid rgba(59,130,246,0.25); border-radius: 16px; box-shadow: 0 10px 20px rgba(59,130,246,0.18), 0 2px 4px rgba(59,130,246,0.08); }
    .btn { background: var(--primary); color:white; border:none; padding:12px 18px; border-radius:10px; cursor:pointer; box-shadow: 0 4px 10px rgba(59,130,246,0.30); }
    .btn:hover { opacity:0.96; transform: translateY(-1px); box-shadow: 0 8px 16px rgba(59,130,246,0.30); }
    .card, .field input, .field select, .nav-links a, .btn, .table { transition: all .2s ease; }
    .section-title { color: var(--primary); }
    /* Predict form styles */
    .form-card { overflow:hidden; }
    .form-header { background: var(--primary); color:#FFF; padding: 10px 16px; font-weight:600; border-top-left-radius:16px; border-top-right-radius:16px; }
    .form-body { padding: 16px; }
    .form-grid { display:grid; grid-template-columns: 1fr; gap: 12px; }
    @media (min-width: 720px) { .form-grid { grid-template-columns: 1fr 1fr; } }
    .field { }
    .field label { display:block; margin-bottom: 6px; color: var(--muted); font-size: 14px; }
    .field input, .field select { width:100%; padding:10px 12px; background:#FFFFFF; color:var(--text); border:1px solid rgba(59,130,246,0.35); border-radius:10px; box-shadow: 0 6px 12px rgba(59,130,246,0.14); }
    .field input:focus, .field select:focus { outline:none; border-color: rgba(59,130,246,0.60); box-shadow: 0 0 0 3px rgba(59,130,246,0.20), 0 8px 16px rgba(59,130,246,0.18); }

    /* Dashboard helpers */
    .grid-2 { display:grid; grid-template-columns: 1.25fr 1fr; gap:16px; }
    .grid-3 { display:grid; grid-template-columns: repeat(3, 1fr); gap:16px; }
    .hero-card { background: linear-gradient(135deg, var(--primary-50), #FFFFFF); border:1px solid var(--border); border-radius:18px; padding:20px; display:flex; align-items:center; gap:20px; }
    .hero-temp { font-size:48px; font-weight:700; color: var(--primary-600); }
    .hero-meta { color: var(--muted); }
    .chip { display:inline-block; padding:6px 10px; border-radius:12px; background: var(--primary-50); color: var(--primary-600); border:1px solid var(--border); font-weight:600; }
     /* Table styles */
     .table { width:100%; border-collapse: collapse; margin-top:8px; border-radius:12px; overflow:hidden; box-shadow: 0 8px 18px rgba(59,130,246,0.16); }
     .table th, .table td { padding:10px 12px; border:1px solid var(--border); text-align:left; }
     .table th { background: var(--primary-50); color: var(--text); font-weight:600; }
     .table tr:nth-child(even) td { background: #FAFCFF; }
 
     @media (max-width: 900px) {
       .sidebar { position: static; height:auto; width:auto; display:flex; align-items:center; padding:10px; }
       .nav-links a { display:inline-block; margin:4px 6px; }
       .container { margin-left: 0; padding:16px; }
       .grid-2, .grid-3 { grid-template-columns:1fr; }
     }
     '''


def nav_bar():
    current = request.path
    links = [
        ("Home", url_for('home')),
        ("About", url_for('about')),
        ("Predict", url_for('predict_get')),
        ("Visualize", url_for('visualize')),
        ("Datasets", url_for('datasets')),
    ]
    link_html = "".join([
        f"<a href='{href}' class='{'active' if current==href or current.startswith(href) else ''}'>{name}</a>"
        for name, href in links
    ])
    return f"""
    <aside class="sidebar">
      <div class="brand" style="font-size:20px; margin-bottom:8px;">Rainfall ML</div>
      <div class="small" style="color:#6B7280; margin-bottom:16px;">Menu</div>
      <nav class="nav-links">
        {link_html}
      </nav>
    </aside>
    """


def fig_to_base64():
    buf = io.BytesIO()
    plt.savefig(buf, bbox_inches='tight', format='png')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('ascii')

def compute_accuracy_from_df(df):
    try:
        # Detect target/label column
        target = None
        for name in ['RainTomorrow','raintomorrow','Target','target','label','Label']:
            if name in df.columns:
                s = df[name]
                if s.dtype == object:
                    y = s.astype(str).str.strip().str.lower().map({'yes':1,'no':0})
                    if y.notna().any():
                        target = y.fillna(0).astype(int)
                        break
                else:
                    try:
                        target = s.fillna(0).astype(int)
                        break
                    except Exception:
                        pass
        if target is None:
            return None
        # Align features to model columns
        X = df.reindex(columns=columns)
        X_imp = imputer.transform(X)
        X_imp_df = pd.DataFrame(X_imp, columns=columns)
        preds = model.predict(X_imp_df)
        acc = float((preds == target.values[:len(preds)]).mean())
        return acc
    except Exception:
        return None

def quick_dataset_accuracy():
    for p in ['balanced_weather_data.csv','weatheraus.csv']:
        if os.path.exists(p):
            try:
                df = pd.read_csv(p)
                acc = compute_accuracy_from_df(df)
                if acc is not None:
                    return acc, p
            except Exception:
                continue
    return None, None

def append_prediction_log(inputs, result_text, confidence, accuracy):
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        headers = ['timestamp','result','confidence','accuracy'] + list(columns)
        exists = os.path.exists(RESULTS_LOG)
        with open(RESULTS_LOG, 'a', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            if not exists:
                w.writerow(headers)
            row = [
                datetime.now().isoformat(timespec='seconds'),
                'YES' if 'YES' in result_text else 'NO',
                f"{confidence:.4f}" if isinstance(confidence, float) else '',
                f"{accuracy:.4f}" if isinstance(accuracy, float) else ''
            ]
            for col in columns:
                row.append(inputs.get(col, ''))
            w.writerow(row)
    except Exception:
        pass

# ----------------------------
# Home
# ----------------------------
@app.route('/')
@app.route('/home')
def home():
    s = get_dashboard_stats()
    humidity_val = s.get('humidity')
    wind_val = s.get('wind')
    temp_val = s.get('temp')
    chance_val = s.get('chance')

    humidity = f"{round(humidity_val,1)}%" if isinstance(humidity_val, float) else '—'
    wind = f"{round(wind_val,1)} km/h" if isinstance(wind_val, float) else '—'
    temp = f"{round(temp_val,1)}°" if isinstance(temp_val, float) else '—'
    chance_pct = f"{round(chance_val*100,1)}%" if isinstance(chance_val, float) else '—'

    status = 'Rainy' if (isinstance(chance_val, float) and chance_val >= 0.5) else 'Sunny'
    icon = '🌧️' if status == 'Rainy' else '☀️'

    chart_html = f"<img class=\"chart-img\" src=\"data:image/png;base64,{s['chart']}\">" if s['chart'] else ''
    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Home • Rainfall AI</title>
        <style>{theme_styles()}</style>
    </head>
    <body>
        {nav_bar()}
        <div class="container">
          <div class="grid-2">
            <div class="card hero-card">
              <div style="font-size:36px">{icon}</div>
              <div>
                <div class="hero-temp">{temp}</div>
                <div class="hero-meta">Today • {status}</div>
                <div class="chip">Chance of rain: {chance_pct}</div>
              </div>
            </div>
            <div class="card">
              <h3 class="section-title">Trend (Last 30)</h3>
              <div style="margin-top:8px">{chart_html}</div>
            </div>
          </div>

          <div style="height:12px"></div>

          <div class="grid-3">
            <div class="card">
              <h3>Humidity</h3>
              <div style="font-size:24px; font-weight:700">{humidity}</div>
              <div class="hero-meta">Average humidity</div>
            </div>
            <div class="card">
              <h3>Wind</h3>
              <div style="font-size:24px; font-weight:700">{wind}</div>
              <div class="hero-meta">Average wind speed</div>
            </div>
            <div class="card">
              <h3>Feels Like</h3>
              <div style="font-size:24px; font-weight:700">{temp}</div>
              <div class="hero-meta">Approx day temperature</div>
            </div>
          </div>
        </div>
    </body>
    </html>
    '''

# ----------------------------
# About
# ----------------------------
@app.route('/about')
def about():
    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <title>About • Rainfall AI</title>
        <style>{theme_styles()}</style>
    </head>
    <body>
        {nav_bar()}
        <div class="container">
          <div class="card" style="padding:24px;">
            <h2 class="section-title">About This Project</h2>
            <p>This application predicts whether it will rain tomorrow using preprocessed weather features and a trained model. The Predict page uses default values derived from the imputer statistics or dataset means to provide stable, realistic inputs that often help accuracy. The Visualize page offers distributions and correlation heatmaps for quick insights.</p>
            <p>Data sources include <code>balanced_weather_data.csv</code> and <code>weatheraus.csv</code>. You can also upload your own CSV datasets under Datasets.</p>
          </div>
        </div>
    </body>
    </html>
    '''

# ----------------------------
# Predict (GET + POST)
# ----------------------------
@app.route('/predict', methods=['GET'])
def predict_get():
    def pick(*names):
        for n in names:
            if n in columns:
                return n
        # fuzzy: contains substring
        low = [c.lower() for c in columns]
        for n in names:
            nn = n.lower()
            for i, c in enumerate(low):
                if nn in c:
                    return columns[i]
        return None

    col_pressure = pick('Pressure3pm','Pressure9am','Pressure')
    col_dew = pick('DewPoint3pm','DewPoint9am','Dewpoint','Dew Point')
    col_humidity = pick('Humidity3pm','Humidity9am','Humidity')
    col_cloud = pick('Cloud3pm','Cloud9am','Cloud')
    col_sun = pick('Sunshine')
    col_wdir = pick('WindDir3pm','WindDir9am','WindDirection')
    col_wspeed = pick('WindSpeed3pm','WindSpeed9am','Wind Speed')

    chosen = [
        ('Pressure', col_pressure, 'number'),
        ('Dewpoint', col_dew, 'number'),
        ('Humidity', col_humidity, 'number'),
        ('Cloud', col_cloud, 'select'),
        ('Sunshine', col_sun, 'number'),
        ('Wind Direction', col_wdir, 'number'),
        ('Wind Speed', col_wspeed, 'number'),
    ]

    # Rainy preset defaults to encourage a 'Yes' prediction
    RAINY_PRESET = {
        'RainToday': 1,
        'Rainfall': 5.0,
        'Humidity3pm': 85.0,
        'Humidity9am': 90.0,
        'Cloud3pm': 7.0,
        'Cloud9am': 7.0,
        'Pressure3pm': 1008.0,
        'Pressure9am': 1006.0,
        'Sunshine': 1.0,
        'Evaporation': 2.0,
        'WindSpeed3pm': 15.0,
        'WindSpeed9am': 12.0,
        'Temp3pm': 18.0,
        'Temp9am': 16.0,
        'MaxTemp': 22.0,
        'MinTemp': 12.0,
    }
    MERGED_DEFAULTS = DEFAULTS.copy()
    for k, v in list(RAINY_PRESET.items()):
        if k in columns:
            MERGED_DEFAULTS[k] = v

    fields_html = ''
    for label, col, kind in chosen:
        if not col:
            continue
        default = MERGED_DEFAULTS.get(col, '')
        if kind == 'select':
            try:
                default_int = int(round(float(default))) if default != '' else 0
            except Exception:
                default_int = 0
            options = ''.join([f'<option value="{i}" {"selected" if i==default_int else ""}>{i}</option>' for i in range(0,10)])
            fields_html += f'''<div class="field"><label>{label}:</label><select name="{col}">{options}</select></div>'''
        else:
            fields_html += f'''<div class="field"><label>{label}:</label><input type="number" step="any" name="{col}" value="{default}"></div>'''

    # Extra fields (optional)
    extra_html = ''
    used = {c for _, c, _ in chosen if c}
    more = ''
    for col in columns:
        if col in used:
            continue
        default = MERGED_DEFAULTS.get(col, '')
        more += f'''<div class="field"><label>{col}</label><input type="number" step="any" name="{col}" value="{default}"></div>'''
    if more:
        extra_html = f'''<details style="margin-top:12px;"><summary style="cursor:pointer;color:var(--muted)">More features</summary><div class="form-grid" style="margin-top:10px;">{more}</div></details>'''

    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Predict • Rainfall AI</title>
        <style>{theme_styles()}</style>
    </head>
    <body>
        {nav_bar()}
        <div class="container">
            <div class="card form-card">
                <div class="form-header">Predict Rainfall</div>
                <div class="form-body">
                    <form action="{url_for('predict_post')}" method="post">
                        <div class="form-grid">{fields_html}</div>
                        {extra_html}
                        <div style="margin-top:16px;">
                            <button class="btn" type="submit" style="width:100%">Predict</button>
                        </div>
                    </form>
                </div>
            </div>
        </div>
    </body>
    </html>
    '''

@app.route('/predict', methods=['POST'])
def predict_post():
    try:
        input_data = {}
        for col in columns:
            value = request.form.get(col)
            if value is None or value.strip() == "":
                input_data[col] = DEFAULTS.get(col, 0.0)
            else:
                try:
                    input_data[col] = float(value)
                except ValueError:
                    input_data[col] = DEFAULTS.get(col, 0.0)

        input_df = pd.DataFrame([input_data], columns=columns)
        input_df = pd.DataFrame(imputer.transform(input_df), columns=columns)
        prediction = model.predict(input_df)[0]
        # Confidence if available
        confidence = None
        try:
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(input_df)
                # Assume class 1 (rain) probability
                confidence = float(proba[0][1])
        except Exception:
            pass

        result_text = "🌧️ YES, it will rain tomorrow!" if prediction == 1 else "☀️ NO, it will not rain tomorrow."
        inputs_table = ''.join([f'<tr><th>{k}</th><td>{round(v,4)}</td></tr>' for k, v in input_data.items()])

        # Snapshot accuracy from available dataset
        acc_snapshot, acc_source = quick_dataset_accuracy()
        append_prediction_log(input_data, result_text, confidence, acc_snapshot)

        acc_line = f"Current model accuracy on <code>{acc_source}</code>: <strong>{round(acc_snapshot*100,2)}%</strong>" if acc_snapshot is not None else "Accuracy unavailable: no labeled target found in datasets."
        conf_line = f"Confidence: {round(confidence*100,2)}%" if isinstance(confidence, float) else "Confidence unavailable for this model."

        return f'''
        <!DOCTYPE html>
        <html>
        <head>
            <title>Result • Rainfall AI</title>
            <style>{theme_styles()}</style>
        </head>
        <body>
            {nav_bar()}
            <div class="container">
              <div class="card" style="padding:26px;">
                <h2 class="section-title">Prediction Result</h2>
                <h3>{result_text}</h3>
                <p>{conf_line}</p>
                <p>{acc_line}</p>
                <h4>Inputs used</h4>
                <table class="table">{inputs_table}</table>
                <div style="margin-top:14px;">
                  <a class="btn" href="{url_for('predict_get')}">Predict Again</a>
                </div>
              </div>
            </div>
        </body>
        </html>
        '''
    except Exception as e:
        return f"<h3 style='color:red;'>❌ Error occurred: {str(e)}</h3>"

# ----------------------------
# Datasets (list + upload)
# ----------------------------
@app.route('/datasets', methods=['GET'])
def datasets():
    # Known base datasets
    known = []
    for fname in ['balanced_weather_data.csv', 'weatheraus.csv']:
        if os.path.exists(fname):
            known.append(fname)

    # Uploaded datasets
    uploaded = []
    if os.path.isdir(DATA_DIR):
        for name in sorted(os.listdir(DATA_DIR)):
            if name.lower().endswith('.csv'):
                uploaded.append(os.path.join(DATA_DIR, name))

    def dataset_row(path):
        try:
            size_kb = round(os.path.getsize(path)/1024, 1)
        except Exception:
            size_kb = '—'
        acc_text = '—'
        badge = ''
        try:
            df = pd.read_csv(path)
            acc = compute_accuracy_from_df(df)
            if isinstance(acc, float):
                acc_pct = round(acc*100, 2)
                badge = '✅' if acc_pct >= 85 else '⚠️'
                acc_text = f"{badge} {acc_pct}%"
        except Exception:
            pass
        return f'<tr><td>{path}</td><td>{size_kb} KB</td><td>{acc_text}</td></tr>'

    rows = ''.join([dataset_row(p) for p in known + uploaded]) or '<tr><td colspan="3">No datasets found.</td></tr>'

    # Recent predictions log (professional table: Date • Inputs • Accuracy)
    latest_ts = ''
    log_rows = ''
    if os.path.exists(RESULTS_LOG):
        try:
            with open(RESULTS_LOG, 'r', encoding='utf-8') as f:
                reader = list(csv.reader(f))
            header = reader[0] if reader else []
            data_rows = reader[1:] if len(reader) > 1 else []
            idx = {name:i for i, name in enumerate(header)}
            # choose key input columns for compact display
            key_groups = [
                ('P', ['Pressure3pm','Pressure9am','Pressure']),
                ('DP', ['DewPoint3pm','DewPoint9am','Dewpoint']),
                ('H', ['Humidity3pm','Humidity9am','Humidity']),
                ('Cloud', ['Cloud3pm','Cloud9am','Cloud']),
                ('Sun', ['Sunshine']),
                ('WD', ['WindDir3pm','WindDir9am','WindDirection']),
                ('WS', ['WindSpeed3pm','WindSpeed9am','Wind Speed'])
            ]
            # show last 10 entries
            for r in data_rows[-10:]:
                ts = r[idx.get('timestamp',0)] if len(r) > 0 else ''
                conf_raw = r[idx.get('confidence',2)] if len(r) > 2 else ''
                latest_ts = ts or latest_ts
                # format date
                try:
                    dt = datetime.fromisoformat(ts)
                    date_str = dt.strftime('%Y-%m-%d %H:%M')
                except Exception:
                    date_str = ts
                # inputs summary
                pairs = []
                for label, names in key_groups:
                    val = ''
                    for nm in names:
                        j = idx.get(nm)
                        if j is not None and j < len(r):
                            val = r[j]
                            if val != '':
                                break
                    if val != '':
                        pairs.append(f"{label}:{val}")
                inputs_str = ', '.join(pairs) if pairs else '—'
                # confidence percent
                try:
                    conf_pct = f"{float(conf_raw)*100:.2f}%"
                except Exception:
                    conf_pct = conf_raw or '—'
                log_rows += f"<tr><td>{date_str}</td><td>{inputs_str}</td><td>{conf_pct}</td></tr>"
        except Exception:
            pass
    latest_line = f"<p><strong>Latest prediction date:</strong> {latest_ts}</p>" if latest_ts else ''
    log_table = f"<table class=\"table\"><tr><th>Date</th><th>Inputs</th><th>Confidence</th></tr>{log_rows}</table>" if log_rows else "<p>No predictions logged yet.</p>"

    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Datasets • Rainfall AI</title>
        <style>{theme_styles()}</style>
    </head>
    <body>
        {nav_bar()}
        <div class="container">
          <div class="card" style="padding:24px;">
            <h2 class="section-title">Datasets</h2>
            <p>Base and uploaded datasets are listed with model accuracy.</p>
            <table class="table"><tr><th>Path</th><th>Size</th><th>Accuracy</th></tr>{rows}</table>
            <h3 style="margin-top:18px;" class="section-title">Upload New CSV</h3>
            <form action="{url_for('datasets_upload')}" method="post" enctype="multipart/form-data">
              <input type="file" name="file" accept=".csv" style="margin-bottom:10px;">
              <button class="btn" type="submit">Upload</button>
            </form>
            <h3 style="margin-top:22px;" class="section-title">Recent Predictions</h3>
            {latest_line}
            {log_table}
          </div>
        </div>
    </body>
    </html>
    '''

@app.route('/datasets/upload', methods=['POST'])
def datasets_upload():
    f = request.files.get('file')
    if not f or f.filename.strip() == '':
        return redirect(url_for('datasets'))
    safe_name = os.path.basename(f.filename)
    save_path = os.path.join(DATA_DIR, safe_name)
    try:
        f.save(save_path)
    except Exception:
        os.makedirs(DATA_DIR, exist_ok=True)
        f.save(save_path)
    return redirect(url_for('datasets'))

# ----------------------------
# Visualizations (dataset selectable)
# ----------------------------
@app.route('/visualize')
def visualize():
    # Decide dataset
    selected = request.args.get('dataset')
    selected_loc = request.args.get('location')
    candidates = []
    for p in ['balanced_weather_data.csv', 'weatheraus.csv']:
        if os.path.exists(p):
            candidates.append(p)
    if os.path.isdir(DATA_DIR):
        for n in sorted(os.listdir(DATA_DIR)):
            if n.lower().endswith('.csv'):
                candidates.append(os.path.join(DATA_DIR, n))

    if not selected or selected not in candidates:
        selected = candidates[0] if candidates else None

    df = None
    if selected:
        try:
            df = pd.read_csv(selected)
        except Exception:
            df = None

    img1 = None
    img2 = None
    selector_html = ''
    accuracy_html = ''
    # Selector form
    if candidates:
        options = ''.join([f'<option value="{c}" {"selected" if c==selected else ""}>{c}</option>' for c in candidates])
        selector_html = f'''<form method="get" action="{url_for('visualize')}" style="margin-bottom:14px;">
            <label style="margin-right:8px;">Dataset</label>
            <select name="dataset" style="padding:10px 12px;border-radius:10px;background:#FFFFFF;color:var(--text);border:1px solid var(--border);box-shadow:0 2px 6px rgba(59,130,246,0.12);">{options}</select>
            <button class="btn" type="submit" style="margin-left:8px;">Load</button>
        </form>'''

    if df is not None:
        # Optional location filter
        loc_selector_html = ''
        if 'Location' in df.columns:
            try:
                locs = sorted([str(x) for x in df['Location'].dropna().unique()])
            except Exception:
                locs = []
            if locs:
                if (not selected_loc) or (selected_loc not in locs):
                    selected_loc = locs[0]
                df = df[df['Location'].astype(str) == selected_loc]
                loc_options = ''.join([f'<option value="{l}" {"selected" if l==selected_loc else ""}>{l}</option>' for l in locs])
                loc_selector_html = f'<label style="margin-left:12px;">Location</label><select name="location" style="padding:10px 12px;border-radius:10px;background:#FFFFFF;color:var(--text);border:1px solid var(--border);box-shadow:0 2px 6px rgba(59,130,246,0.12);">{loc_options}</select>'
        # Rebuild selector to include location (if available)
        if candidates:
            options = ''.join([f'<option value="{c}" {"selected" if c==selected else ""}>{c}</option>' for c in candidates])
            selector_html = f'''<form method="get" action="{url_for('visualize')}" style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                <label>Dataset</label>
                <select name="dataset" style="padding:10px 12px;border-radius:10px;background:#FFFFFF;color:var(--text);border:1px solid var(--border);box-shadow:0 2px 6px rgba(59,130,246,0.12);">{options}</select>
                {loc_selector_html}
                <button class="btn" type="submit">Load</button>
            </form>'''
        # Accuracy on selected dataset (if target present)
        acc = compute_accuracy_from_df(df)
        if acc is not None:
            acc_pct = round(acc*100,2)
            badge = '✅' if acc_pct >= 85 else '⚠️'
            suffix = f" (Location: {selected_loc})" if selected_loc else ""
            accuracy_html = f"<p><strong>Accuracy on selected dataset{suffix}:</strong> {badge} {acc_pct}%</p>"
        else:
            accuracy_html = "<p>Accuracy unavailable: no target/label column detected.</p>"

        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        sns.set_style("whitegrid")
        # Distribution plot
        plt.figure(figsize=(8,5))
        sel = None
        for candidate in ['Rainfall','Humidity3pm','Temp3pm','Pressure3pm']:
            if candidate in df.columns and pd.api.types.is_numeric_dtype(df[candidate]):
                sel = candidate
                break
        if sel is None and num_cols:
            sel = num_cols[0]
        if sel:
            sns.histplot(df[sel].dropna(), bins=30, kde=True, color='#3B82F6')
            plt.title(f'Distribution of {sel}')
            plt.xlabel(sel)
            plt.ylabel('Count')
            img1 = fig_to_base64()
            plt.close()
        # Correlation heatmap
        if num_cols:
            plt.figure(figsize=(8,6))
            corr = df[num_cols].corr().round(2)
            sns.heatmap(corr, cmap='Blues', linewidths=0.3)
            plt.title('Correlation Heatmap (numeric)')
            img2 = fig_to_base64()
            plt.close()

    html_imgs = ''
    if img1:
        html_imgs += f'<h3 class="section-title">Distribution</h3><img style="max-width:100%;border-radius:10px;" src="data:image/png;base64,{img1}">' 
    if img2:
        html_imgs += f'<h3 class="section-title">Correlation Heatmap</h3><img style="max-width:100%;border-radius:10px;" src="data:image/png;base64,{img2}">' 
    if not html_imgs:
        html_imgs = "<p>No dataset available or numeric columns found.</p>"

    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Visualize • Rainfall AI</title>
        <style>{theme_styles()}</style>
    </head>
    <body>
        {nav_bar()}
        <div class="container">
          <div class="card" style="padding:24px;">
            <h2 class="section-title">Visualizations</h2>
            {selector_html}
            {accuracy_html}
            {html_imgs}
          </div>
        </div>
    </body>
    </html>
    '''

# Dashboard stats helper
def get_dashboard_stats():
    stats = { 'humidity': None, 'wind': None, 'rain_cm': None, 'temp': None, 'chance': None, 'chart': None, 'source': None }
    df = None
    for p in ['balanced_weather_data.csv','weatheraus.csv']:
        if os.path.exists(p):
            try:
                df = pd.read_csv(p)
                stats['source'] = p
                break
            except Exception:
                pass
    def safe_mean(col):
        if df is not None and col in df.columns:
            try:
                return float(pd.to_numeric(df[col], errors='coerce').dropna().mean())
            except Exception:
                return None
        return None
    # Populate metrics
    stats['humidity'] = safe_mean('Humidity3pm') or safe_mean('Humidity9am')
    stats['wind'] = safe_mean('WindSpeed3pm') or safe_mean('WindSpeed9am')
    rainfall_mm = safe_mean('Rainfall')
    stats['rain_cm'] = (rainfall_mm/10.0) if isinstance(rainfall_mm, float) else None
    stats['temp'] = safe_mean('Temp3pm') or safe_mean('Temp9am')
    # Chance of rain from defaults
    try:
        df_def = pd.DataFrame([DEFAULTS], columns=columns)
        df_def = pd.DataFrame(imputer.transform(df_def), columns=columns)
        if hasattr(model, 'predict_proba'):
            stats['chance'] = float(model.predict_proba(df_def)[0][1])
    except Exception:
        pass
    # Create simple line chart from an available column
    try:
        series = None
        for c in ['Temp3pm','Humidity3pm','Rainfall']:
            if df is not None and c in df.columns:
                series = pd.to_numeric(df[c], errors='coerce').dropna().head(8)
                if len(series):
                    break
        if series is not None and len(series):
            plt.figure(figsize=(8,3))
            sns.lineplot(x=range(len(series)), y=series.values, color='#60A5FA')
            plt.fill_between(range(len(series)), series.values, alpha=0.15, color='#60A5FA')
            plt.xticks([]); plt.yticks([]); plt.title('Upcoming hours')
            stats['chart'] = fig_to_base64()
            plt.close()
    except Exception:
        pass
    return stats

# ----------------------------
# ▶️ Run Flask App
# ----------------------------
if __name__ == '__main__':
    app.run(debug=True)
