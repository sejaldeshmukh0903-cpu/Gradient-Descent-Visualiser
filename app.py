"""
GRADIENT DESCENT VISUALISER
============================
An interactive tool that shows how neural networks learn.

What it does:
  - Plots a 3D loss surface (the "landscape" the model is trying to navigate)
  - Animates a ball rolling down that surface — that ball IS gradient descent
  - Shows the 2D loss curve updating in real time
  - Lets you change learning rate and optimizer and see what happens

How to run:
  python app.py
  Then open http://127.0.0.1:8050 in your browser
"""

import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, callback
import dash_bootstrap_components as dbc

# ── Maths: Loss surfaces ──────────────────────────────────────────────────
def beale(x, y):
    """
    Beale function — a classic optimisation test surface.
    Has a narrow curved valley that tricks simple optimisers.
    Global minimum at (3, 0.5).
    Perfect for showing WHY learning rate matters.
    """
    term1 = (1.5   - x + x*y)**2
    term2 = (2.25  - x + x*y**2)**2
    term3 = (2.625 - x + x*y**3)**2
    return np.log1p(term1 + term2 + term3)  # log makes surface visible

def rosenbrock(x, y):
    """
    Rosenbrock "banana" function.
    Has a long curved valley — easy to find the valley, hard to follow it.
    Global minimum at (1, 1).
    """
    return np.log1p((1 - x)**2 + 100*(y - x**2)**2)

def simple_bowl(x, y):
    """
    Simple quadratic bowl — easiest surface.
    Shows clean gradient descent with no tricks.
    Global minimum at (0, 0).
    """
    return 0.5*x**2 + 2*y**2

SURFACES = {
    'Simple Bowl (Quadratic)': {
        'fn': simple_bowl,
        'start': (-3.5, 3.5),
        'xlim': (-4, 4),
        'ylim': (-4, 4),
        'desc': 'A simple curved bowl. The easiest surface — gradient descent always finds the minimum cleanly.'
    },
    'Rosenbrock (Banana)': {
        'fn': rosenbrock,
        'start': (-1.5, 2.5),
        'xlim': (-2, 2),
        'ylim': (-1, 3),
        'desc': 'A long curved banana valley. Easy to reach the valley, hard to follow it to the minimum at (1,1).'
    },
    'Beale Function': {
        'fn': beale,
        'start': (-3.5, -3.5),
        'xlim': (-4, 4),
        'ylim': (-4, 4),
        'desc': 'A tricky surface with a narrow curved valley. Great for showing why learning rate matters.'
    },
}

# ── Maths: Optimisers ────────────────────────────────────────────────────
def compute_gradient(fn, x, y, eps=1e-5):
    """
    Numerical gradient — rise over run in both directions.
    This is the direction of steepest ascent.
    We go the OPPOSITE direction (descent).
    """
    dx = (fn(x + eps, y) - fn(x - eps, y)) / (2 * eps)
    dy = (fn(x, y + eps) - fn(x, y - eps)) / (2 * eps)
    return dx, dy

def run_optimizer(fn, start, lr, optimizer, n_steps=80):
    """
    Simulate an optimiser walking down the loss surface.

    Returns a list of (x, y, loss) at each step — the path the
    ball takes rolling down the hill.

    Optimisers:
      SGD     — pure gradient descent, simplest possible
      Momentum — remembers previous direction, moves faster in valleys
      Adam    — adapts learning rate per parameter, most popular in practice
      RMSProp — adapts learning rate based on recent gradient magnitudes
    """
    x, y = float(start[0]), float(start[1])
    path = [(x, y, float(fn(x, y)))]

    # Momentum state
    vx, vy = 0.0, 0.0

    # Adam state
    mx, my = 0.0, 0.0   # first moment (mean)
    vx2, vy2 = 0.0, 0.0 # second moment (variance)
    beta1, beta2 = 0.9, 0.999
    eps_adam = 1e-8

    # RMSProp state
    rmsx, rmsy = 0.0, 0.0
    rho = 0.9

    for t in range(1, n_steps + 1):
        dx, dy = compute_gradient(fn, x, y)

        # Clip gradients to prevent explosion on steep surfaces
        clip = 10.0
        dx = max(-clip, min(clip, dx))
        dy = max(-clip, min(clip, dy))

        if optimizer == 'SGD':
            x -= lr * dx
            y -= lr * dy

        elif optimizer == 'Momentum':
            mu = 0.9
            vx = mu * vx - lr * dx
            vy = mu * vy - lr * dy
            x += vx
            y += vy

        elif optimizer == 'Adam':
            mx = beta1*mx + (1-beta1)*dx
            my = beta1*my + (1-beta1)*dy
            vx2 = beta2*vx2 + (1-beta2)*dx**2
            vy2 = beta2*vy2 + (1-beta2)*dy**2
            mx_hat = mx / (1 - beta1**t)
            my_hat = my / (1 - beta2**t)
            vx2_hat = vx2 / (1 - beta2**t)
            vy2_hat = vy2 / (1 - beta2**t)
            x -= lr * mx_hat / (np.sqrt(vx2_hat) + eps_adam)
            y -= lr * my_hat / (np.sqrt(vy2_hat) + eps_adam)

        elif optimizer == 'RMSProp':
            rmsx = rho*rmsx + (1-rho)*dx**2
            rmsy = rho*rmsy + (1-rho)*dy**2
            x -= lr * dx / (np.sqrt(rmsx) + 1e-8)
            y -= lr * dy / (np.sqrt(rmsy) + 1e-8)

        loss = float(fn(x, y))
        path.append((x, y, loss))

        # Stop early if converged
        if loss < 1e-6:
            break

    return path

# ── App layout ────────────────────────────────────────────────────────────
app = Dash(__name__, external_stylesheets=[dbc.themes.DARKLY])
app.title = 'Gradient Descent Visualiser'

CARD_STYLE = {
    'background': '#1e2130',
    'border': '1px solid #2d3250',
    'borderRadius': '10px',
    'padding': '20px',
    'marginBottom': '16px'
}

LABEL_STYLE = {
    'color': '#a0aec0',
    'fontSize': '12px',
    'fontWeight': '600',
    'letterSpacing': '0.08em',
    'textTransform': 'uppercase',
    'marginBottom': '6px'
}

app.layout = dbc.Container([

    # ── Header ────────────────────────────────────────────────
    html.Div([
        html.H1('Gradient Descent Visualiser',
                style={'color': '#e2e8f0', 'fontWeight': '700',
                       'fontSize': '28px', 'marginBottom': '4px'}),
        html.P('Watch a neural network learn in real time — '
               'adjust parameters and see how the optimiser navigates the loss surface.',
               style={'color': '#718096', 'fontSize': '14px', 'marginBottom': '0'}),
    ], style={'padding': '28px 0 20px 0'}),

    dbc.Row([

        # ── LEFT PANEL — controls ──────────────────────────────
        dbc.Col([

            html.Div([
                html.P('LOSS SURFACE', style=LABEL_STYLE),
                dcc.Dropdown(
                    id='surface-select',
                    options=[{'label': k, 'value': k} for k in SURFACES],
                    value='Beale Function',
                    clearable=False,
                    style={'background': '#2d3250', 'color': '#000'}
                ),
                html.P(id='surface-desc',
                       style={'color': '#718096', 'fontSize': '12px',
                              'marginTop': '8px', 'marginBottom': '0'}),
            ], style=CARD_STYLE),

            html.Div([
                html.P('OPTIMISER', style=LABEL_STYLE),
                dcc.RadioItems(
                    id='optimizer-select',
                    options=[
                        {'label': ' SGD (vanilla)', 'value': 'SGD'},
                        {'label': ' Momentum',      'value': 'Momentum'},
                        {'label': ' Adam',          'value': 'Adam'},
                        {'label': ' RMSProp',       'value': 'RMSProp'},
                    ],
                    value='Adam',
                    labelStyle={'display': 'block', 'color': '#e2e8f0',
                                'marginBottom': '8px', 'cursor': 'pointer'},
                ),
            ], style=CARD_STYLE),

            html.Div([
                html.P('LEARNING RATE', style=LABEL_STYLE),
                dcc.Slider(
                    id='lr-slider',
                    min=-4, max=0, step=0.25,
                    value=-1,
                    marks={
                        -4: {'label': '0.0001', 'style': {'color': '#718096'}},
                        -3: {'label': '0.001',  'style': {'color': '#718096'}},
                        -2: {'label': '0.01',   'style': {'color': '#718096'}},
                        -1: {'label': '0.1',    'style': {'color': '#718096'}},
                        0:  {'label': '1.0',    'style': {'color': '#718096'}},
                    },
                    tooltip={'placement': 'bottom', 'always_visible': False}
                ),
                html.P(id='lr-display',
                       style={'color': '#48bb78', 'fontSize': '13px',
                              'marginTop': '8px', 'fontWeight': '600'}),
            ], style=CARD_STYLE),

            html.Div([
                html.P('ANIMATION SPEED', style=LABEL_STYLE),
                dcc.Slider(
                    id='speed-slider',
                    min=50, max=500, step=50, value=200,
                    marks={
                        50:  {'label': 'Fast',  'style': {'color': '#718096'}},
                        200: {'label': 'Normal','style': {'color': '#718096'}},
                        500: {'label': 'Slow',  'style': {'color': '#718096'}},
                    },
                ),
            ], style=CARD_STYLE),

            dbc.Button('▶  Run Animation', id='run-btn',
                       color='primary', size='lg',
                       style={'width': '100%', 'fontWeight': '700',
                              'fontSize': '15px', 'borderRadius': '8px'}),

            # Stats box
            html.Div(id='stats-box', style={**CARD_STYLE, 'marginTop': '16px'}),

        ], width=3),

        # ── RIGHT PANEL — charts ───────────────────────────────
        dbc.Col([

            # 3D surface
            html.Div([
                html.P('3D LOSS SURFACE', style=LABEL_STYLE),
                dcc.Graph(id='surface-3d',
                          style={'height': '420px'},
                          config={'displayModeBar': False}),
            ], style=CARD_STYLE),

            # 2D loss curve
            html.Div([
                html.P('LOSS OVER TRAINING STEPS', style=LABEL_STYLE),
                dcc.Graph(id='loss-curve',
                          style={'height': '220px'},
                          config={'displayModeBar': False}),
            ], style=CARD_STYLE),

        ], width=9),
    ]),

    # Hidden store for path data
    dcc.Store(id='path-store'),
    dcc.Interval(id='anim-interval', interval=200, n_intervals=0, disabled=True),
    dcc.Store(id='anim-step', data=0),
    dcc.Store(id='speed-store', data=200),

], fluid=True, style={'background': '#0f1117', 'minHeight': '100vh'})


# ── Callbacks ─────────────────────────────────────────────────────────────

@app.callback(
    Output('surface-desc', 'children'),
    Output('lr-display', 'children'),
    Input('surface-select', 'value'),
    Input('lr-slider', 'value'),
)
def update_labels(surface, lr_log):
    lr = 10 ** lr_log
    desc = SURFACES[surface]['desc']
    return desc, f'Learning rate: {lr:.4f}'


@app.callback(
    Output('path-store', 'data'),
    Output('anim-step', 'data'),
    Output('anim-interval', 'disabled'),
    Output('anim-interval', 'interval'),
    Input('run-btn', 'n_clicks'),
    State('surface-select', 'value'),
    State('optimizer-select', 'value'),
    State('lr-slider', 'value'),
    State('speed-slider', 'value'),
    prevent_initial_call=True,
)
def start_animation(n_clicks, surface, optimizer, lr_log, speed):
    lr  = 10 ** lr_log
    cfg = SURFACES[surface]
    path = run_optimizer(cfg['fn'], cfg['start'], lr, optimizer, n_steps=80)
    return path, 0, False, speed


@app.callback(
    Output('surface-3d', 'figure'),
    Output('loss-curve', 'figure'),
    Output('stats-box', 'children'),
    Output('anim-step', 'data', allow_duplicate=True),
    Output('anim-interval', 'disabled', allow_duplicate=True),
    Input('anim-interval', 'n_intervals'),
    State('path-store', 'data'),
    State('anim-step', 'data'),
    State('surface-select', 'value'),
    State('optimizer-select', 'value'),
    State('lr-slider', 'value'),
    prevent_initial_call=True,
)
def update_charts(n_intervals, path, step, surface, optimizer, lr_log):
    if path is None:
        return go.Figure(), go.Figure(), '', 0, True

    cfg = SURFACES[surface]
    fn  = cfg['fn']
    xl  = cfg['xlim']
    yl  = cfg['ylim']

    # Advance step
    step = min(step + 1, len(path) - 1)
    done = (step >= len(path) - 1)

    # Current path up to this step
    xs = [p[0] for p in path[:step+1]]
    ys = [p[1] for p in path[:step+1]]
    zs = [p[2] for p in path[:step+1]]

    # ── 3D surface ────────────────────────────────────────────
    res = 60
    xx = np.linspace(xl[0], xl[1], res)
    yy = np.linspace(yl[0], yl[1], res)
    XX, YY = np.meshgrid(xx, yy)
    ZZ = fn(XX, YY)

    fig3d = go.Figure()

    # Surface
    fig3d.add_trace(go.Surface(
        x=XX, y=YY, z=ZZ,
        colorscale='Viridis',
        opacity=0.85,
        showscale=False,
        contours=dict(z=dict(show=True, usecolormap=True, highlightcolor='white', project_z=True)),
        name='Loss Surface'
    ))

    # Path taken so far
    if len(xs) > 1:
        fig3d.add_trace(go.Scatter3d(
            x=xs[:-1], y=ys[:-1], z=zs[:-1],
            mode='lines',
            line=dict(color='#f6ad55', width=4),
            name='Path'
        ))

    # Current position — the ball
    fig3d.add_trace(go.Scatter3d(
        x=[xs[-1]], y=[ys[-1]], z=[zs[-1]],
        mode='markers',
        marker=dict(size=8, color='#fc8181', symbol='circle',
                    line=dict(color='white', width=2)),
        name='Current Position'
    ))

    # Start point
    fig3d.add_trace(go.Scatter3d(
        x=[xs[0]], y=[ys[0]], z=[zs[0]],
        mode='markers',
        marker=dict(size=6, color='#68d391', symbol='circle'),
        name='Start'
    ))

    fig3d.update_layout(
        scene=dict(
            xaxis=dict(title='Weight W₁', backgroundcolor='#1e2130',
                       gridcolor='#2d3250', color='#a0aec0'),
            yaxis=dict(title='Weight W₂', backgroundcolor='#1e2130',
                       gridcolor='#2d3250', color='#a0aec0'),
            zaxis=dict(title='Loss', backgroundcolor='#1e2130',
                       gridcolor='#2d3250', color='#a0aec0'),
            bgcolor='#1e2130',
        ),
        paper_bgcolor='#1e2130',
        plot_bgcolor='#1e2130',
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
        scene_camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
        annotations=[dict(
            text=f'Step {step}/{len(path)-1}  |  {optimizer}  |  lr={10**lr_log:.4f}',
            xref='paper', yref='paper', x=0.01, y=0.98,
            showarrow=False, font=dict(color='#a0aec0', size=11),
            bgcolor='rgba(0,0,0,0.4)'
        )]
    )

    # ── 2D loss curve ─────────────────────────────────────────
    all_losses = [p[2] for p in path]
    fig2d = go.Figure()

    # Full path (faded)
    fig2d.add_trace(go.Scatter(
        x=list(range(len(all_losses))),
        y=all_losses,
        mode='lines',
        line=dict(color='#2d3250', width=2),
        showlegend=False
    ))

    # Progress so far
    fig2d.add_trace(go.Scatter(
        x=list(range(step+1)),
        y=zs,
        mode='lines',
        line=dict(color='#63b3ed', width=2.5),
        fill='tozeroy',
        fillcolor='rgba(99,179,237,0.1)',
        name='Loss',
        showlegend=False
    ))

    # Current point
    fig2d.add_trace(go.Scatter(
        x=[step], y=[zs[-1]],
        mode='markers',
        marker=dict(size=9, color='#fc8181',
                    line=dict(color='white', width=2)),
        showlegend=False
    ))

    fig2d.update_layout(
        paper_bgcolor='#1e2130',
        plot_bgcolor='#1e2130',
        margin=dict(l=40, r=20, t=10, b=40),
        xaxis=dict(title='Training Step', color='#a0aec0',
                   gridcolor='#2d3250', showgrid=True),
        yaxis=dict(title='Loss Value', color='#a0aec0',
                   gridcolor='#2d3250', showgrid=True),
        font=dict(color='#a0aec0'),
    )

    # ── Stats box ─────────────────────────────────────────────
    initial_loss = path[0][2]
    current_loss = zs[-1]
    reduction    = (initial_loss - current_loss) / initial_loss * 100

    stats = html.Div([
        html.P('TRAINING STATS', style=LABEL_STYLE),
        html.Div([
            html.Span('Step ', style={'color': '#718096', 'fontSize': '13px'}),
            html.Span(f'{step} / {len(path)-1}',
                      style={'color': '#e2e8f0', 'fontWeight': '700', 'fontSize': '16px'}),
        ], style={'marginBottom': '8px'}),
        html.Div([
            html.Span('Initial loss ', style={'color': '#718096', 'fontSize': '12px'}),
            html.Span(f'{initial_loss:.4f}',
                      style={'color': '#fc8181', 'fontWeight': '600'}),
        ], style={'marginBottom': '4px'}),
        html.Div([
            html.Span('Current loss ', style={'color': '#718096', 'fontSize': '12px'}),
            html.Span(f'{current_loss:.4f}',
                      style={'color': '#68d391', 'fontWeight': '600'}),
        ], style={'marginBottom': '4px'}),
        html.Div([
            html.Span('Reduction ', style={'color': '#718096', 'fontSize': '12px'}),
            html.Span(f'{reduction:.1f}%',
                      style={'color': '#63b3ed', 'fontWeight': '700', 'fontSize': '15px'}),
        ], style={'marginBottom': '4px'}),
        html.Div([
            html.Span('Position  ', style={'color': '#718096', 'fontSize': '12px'}),
            html.Span(f'({xs[-1]:.3f}, {ys[-1]:.3f})',
                      style={'color': '#e2e8f0', 'fontSize': '12px'}),
        ]),
        html.Div(
            '✅ Converged!' if done else '⏳ Running...',
            style={
                'marginTop': '12px',
                'color': '#68d391' if done else '#f6ad55',
                'fontWeight': '700', 'fontSize': '13px'
            }
        )
    ])

    return fig3d, fig2d, stats, step, done


if __name__ == '__main__':
    print("=" * 55)
    print("  Gradient Descent Visualiser")
    print("=" * 55)
    print("\n  Open your browser and go to:")
    print("  http://127.0.0.1:8050\n")
    app.run(debug=False)
