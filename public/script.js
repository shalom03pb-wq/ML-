let dashboardData = null;

const premiumLayout = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    font: { color: '#94a3b8', family: "'Outfit', sans-serif" },
    margin: { t: 30, r: 20, l: 40, b: 40 },
    xaxis: { gridcolor: 'rgba(255,255,255,0.06)', zerolinecolor: 'rgba(255,255,255,0.1)' },
    yaxis: { gridcolor: 'rgba(255,255,255,0.06)', zerolinecolor: 'rgba(255,255,255,0.1)' }
};

document.addEventListener('DOMContentLoaded', () => {
    const links = document.querySelectorAll('nav a');
    const subtitle = document.getElementById('page-subtitle');
    const title = document.getElementById('page-title');
    
    links.forEach((link, idx) => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            links.forEach(l => l.classList.remove('active'));
            link.classList.add('active');
            
            document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
            document.getElementById(link.dataset.target).classList.add('active');
            
            const nName = link.innerText.trim();
            subtitle.innerText = `Module 0${idx + 1}`;
            title.innerText = nName;
            
            if(link.dataset.target === 'shotmap' && dashboardData) drawPitch();
        });
    });

    fetch('dashboard_data.json?v=' + new Date().getTime())
        .then(res => res.json())
        .then(data => {
            dashboardData = data;
            initEDA();
            initPredictor();
            initMetrics();
            initComparative();
            initPitchFilters();
        })
        .catch(err => {
            console.error("Error", err);
            title.innerHTML += " <span style='color:#f43f5e; font-size:1rem'>[Error JSON] Pre-computa los datos primero con Python.</span>";
        });
});

function initEDA() {
    const d = dashboardData.eda;
    
    // Impacto Big Chance
    Plotly.newPlot('chart-bc', [{
        x: ['Normal Shot', 'Big Chance'],
        y: [d.big_chance.normal, d.big_chance.big_chance],
        type: 'bar',
        marker: { 
            color: ['rgba(56, 189, 248, 0.6)', 'rgba(244, 63, 94, 0.8)'], 
            line: {color: ['#00f3ff', '#f43f5e'], width: 2}, borderRadius: 10 
        },
        text: [d.big_chance.normal.toFixed(1)+'%', d.big_chance.big_chance.toFixed(1)+'%'],
        textposition: 'auto', hoverinfo: 'none'
    }], { ...premiumLayout, title: false });

    // Timeline Clutch
    Plotly.newPlot('chart-time', [{
        x: d.time_evolution.labels,
        y: d.time_evolution.conversions,
        type: 'scatter', mode: 'lines+markers',
        line: { color: '#00f3ff', width: 4, shape: 'spline' },
        marker: { size: 10, color: '#fff', line: {color: '#00f3ff', width: 3} }
    }], { ...premiumLayout, title: false });

    // Head vs Foot
    Plotly.newPlot('chart-head', [{
        x: ['Con el Pie', 'De Cabeza'],
        y: [d.head_rate.pie, d.head_rate.cabeza],
        type: 'bar',
        marker: { color: ['#818cf8', '#a78bfa'], line: {color: '#c084fc', width:2}, borderRadius: 8},
        text: [d.head_rate.pie.toFixed(1)+'%', d.head_rate.cabeza.toFixed(1)+'%'],
        textposition: 'auto'
    }], { ...premiumLayout, title: false });

    // Dist Goals Distribution (Boxplot visualization approximation)
    Plotly.newPlot('chart-dist', [
        { y: d.dist_fails, type: 'box', name: 'Fallo', marker: {color: 'rgba(255,255,255,0.4)'}, boxpoints: 'all', jitter: 0.3},
        { y: d.dist_goals, type: 'box', name: 'Gol', marker: {color: '#00f3ff'}, boxpoints: 'all', jitter: 0.3}
    ], { ...premiumLayout, title: false, yaxis: {...premiumLayout.yaxis, title: 'Distancia Euclidiana'} });
}

function initMetrics() {
    const k = dashboardData.metrics;
    Plotly.newPlot('chart-cm', [{
        z: k.xg_cm,
        x: ['Predicho: Fallo', 'Predicho: Gol'],
        y: ['Real: Fallo', 'Real: Gol'],
        type: 'heatmap',
        colorscale: [['0.0', 'rgba(0, 243, 255, 0.05)'],['0.5', 'rgba(0, 243, 255, 0.5)'],['1.0', '#7c3aed']],
        showscale: false
    }], {
        ...premiumLayout, margin: {t:20, l:80, r:20, b:40},
        annotations: k.xg_cm.flatMap((row, i) => row.map((val, j) => ({
            x: j, y: i, text: String(val), showarrow: false, font: {color: '#fff', size:20, family:'Space Grotesk'}
        })))
    });
}

function initComparative() {
    const r = dashboardData.metrics.auc_comparative;
    Plotly.newPlot('chart-compare', [{
        x: ['Regresión Logística', 'Random Forest', 'XGBoost'],
        y: [r.log, r.rf, r.xgb],
        type: 'scatter', mode: 'lines+markers',
        line: { color: '#f43f5e', width: 4 },
        marker: { size: 18, color: ['#00f3ff', '#a78bfa', '#f472b6'], line: {color: 'white', width:3} }
    }], { 
        ...premiumLayout, title: 'AUC - ROC Progression',
        yaxis: {...premiumLayout.yaxis, range: [0.70, 0.98]}
    });
}

function initPredictor() {
    const a = document.getElementById('team-a');
    const b = document.getElementById('team-b');
    dashboardData.teams.forEach(t => { a.add(new Option(t, t)); b.add(new Option(t, t)); });
    if(a.options.length > 1) b.selectedIndex = 1;

    const updatePred = () => {
        const valA = a.value; const valB = b.value;
        if(valA === valB) return;
        
        const match = dashboardData.matchups.find(m => m.team_a === valA && m.team_b === valB) || {};
        const h = match.home_prob || 0.33, d = match.draw_prob || 0.33, aw = match.away_prob || 0.33;
        const tg = match.total_goals_pred || 2.5;

        document.getElementById('res-home').innerText = (h*100).toFixed(1)+'%';
        document.getElementById('res-draw').innerText = (d*100).toFixed(1)+'%';
        document.getElementById('res-away').innerText = (aw*100).toFixed(1)+'%';
        document.getElementById('res-goals').innerText = tg.toFixed(2);

        Plotly.newPlot('chart-pie', [{
            values: [h, d, aw], labels: [valA, 'Empate', valB],
            type: 'pie', hole: .65, textinfo: 'none', hoverinfo: 'label+percent',
            marker: { colors: ['#00f3ff', '#facc15', '#f43f5e'], line: {color: '#030712', width: 4} }
        }], { ...premiumLayout, showlegend: true, legend: {orientation: 'h', y:-0.2}, margin: {t:10, b:40, l:10, r:10} });
    };

    a.addEventListener('change', updatePred);
    b.addEventListener('change', updatePred);
    updatePred();
}

function initPitchFilters() {
    const fg = document.getElementById('filter-goal');
    const fvg = document.getElementById('filter-xg');
    const display = document.getElementById('xg-val');

    [fg, fvg].forEach(e => e.addEventListener('change', () => {
        if(e === fvg) display.innerText = parseFloat(fvg.value).toFixed(2);
        drawPitch();
    }));
}

function drawPitch() {
    if(!dashboardData) return;
    const filterRes = document.getElementById('filter-goal').value;
    const filterXg = parseFloat(document.getElementById('filter-xg').value);

    const shots = dashboardData.shots.filter(s => {
        if(s.xG < filterXg) return false;
        if(filterRes !== 'all' && s.is_goal != filterRes) return false;
        return true;
    });

    const goles = shots.filter(s => s.is_goal == 1);
    const fallos = shots.filter(s => s.is_goal == 0);

    const reqLine = {color: "#1e293b", width: 2};
    const shapes = [
        { type: "rect", x0: 0, y0: 0, x1: 100, y1: 100, fillcolor: "#0f172a", line: reqLine },
        { type: "line", x0: 50, y0: 0, x1: 50, y1: 100, line: reqLine },
        { type: "circle", x0: 40, y0: 40, x1: 60, y1: 60, line: reqLine },
        { type: "rect", x0: 0, y0: 21.1, x1: 17, y1: 78.9, line: reqLine },
        { type: "rect", x0: 83, y0: 21.1, x1: 100, y1: 78.9, line: reqLine },
        { type: "rect", x0: 0, y0: 45.2, x1: 0.2, y1: 54.8, line: {color: "#f43f5e", width:3} },
        { type: "rect", x0: 100, y0: 45.2, x1: 99.8, y1: 54.8, line: {color: "#00f3ff", width:3} }
    ];

    const data = [];
    if(fallos.length) {
        data.push({ x: fallos.map(s => s.x), y: fallos.map(s => s.y), mode: 'markers', marker: {size: fallos.map(s => (s.xG*30)+4), color: 'rgba(148, 163, 184, 0.2)', line:{color:'rgba(255,255,255,0.1)', width:1}}, name: 'Fallo', hoverinfo: 'none' });
    }
    if(goles.length) {
        data.push({ x: goles.map(s => s.x), y: goles.map(s => s.y), mode: 'markers', marker: { size: goles.map(s => (s.xG*45)+8), color: 'rgba(244, 63, 94, 0.8)', line:{color:'#ff0055', width:2} }, name: 'Gol', text: goles.map(s => `<b>xG (Ensamblado): ${s.xG.toFixed(3)}</b><br>Minuto: ${s.minute}'`), hoverinfo: 'text' });
    }

    Plotly.newPlot('ptich-plotly', data, { shapes: shapes, xaxis: {visible: false, range:[-2, 102]}, yaxis: {visible: false, range:[-2, 102]}, plot_bgcolor: "transparent", paper_bgcolor: "transparent", margin: {l:20, r:20, t:20, b:20}, showlegend: false, hoverlabel: { bgcolor: "#1e293b", font: {family: "'Outfit'", color: 'white'} } }, {displayModeBar: false});
}
