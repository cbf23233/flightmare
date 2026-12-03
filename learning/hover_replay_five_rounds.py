"""Replay the five Flightmare hover experiments together in an offline browser."""
import argparse
from html import escape
import json
from pathlib import Path

import numpy as np


RUNS = [
    "ppo_baseline_20261203_204128",
    "ppo_hover_v2_20261203_214753",
    "ppo_hover_v2_20261203_222434",
    "ppo_hover_v4_20261203_223944",
    "ppo_hover_v5_20261203_225144",
]
COLORS = ["#56657f", "#ad393c", "#946500", "#8051b3", "#007765"]
LABELS = ["第一轮", "第二轮", "第三轮", "第四轮", "第五轮"]
DT = 0.02


def rollout(run, remove_bias=False, dx=0.5):
    """Return observations with height expressed as z-5 for plotting."""
    from stable_baselines3 import PPO
    from learning.gymnasium_env import FlightmareEnv, HoverErrorEnv

    run = Path(run)
    absolute = run.name in RUNS[:3]
    model = PPO.load(run / "best_model/best_model.zip", device="cpu")
    state = np.zeros(13, dtype=np.float32)
    state[0], state[2], state[3] = dx, 5, 1
    env_cls = FlightmareEnv if absolute else HoverErrorEnv
    env = env_cls(initial_state=state, randomize_initial_state=False)
    try:
        obs, _ = env.reset(seed=1004)
        bias = np.zeros(4, dtype=np.float32)
        if remove_bias:
            ref = np.zeros_like(obs)
            ref[2] = 5 if absolute else 0
            bias, _ = model.predict(ref, deterministic=True)
        rows = [obs.copy()]
        for _ in range(2000):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, truncated, _ = env.step(np.clip(action - bias, -1, 1))
            rows.append(obs.copy())
            if done or truncated:
                break
        obs = np.asarray(rows)
        if absolute:
            obs[:, 2] -= 5
        return obs
    finally:
        env.close()


PAGE = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>悬停策略回放</title><style>
*{box-sizing:border-box}body{font:16px system-ui,sans-serif;color:#23303c;background:#f3f6f8;max-width:1200px;margin:auto;padding:20px}
h1{font-size:1.5rem}nav,section{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:12px 0}
button{font:inherit;background:white;color:inherit;border:1px solid #9caab5;border-radius:6px;padding:5px 12px;cursor:pointer}
nav button{border-bottom:4px solid var(--color)}nav button[aria-pressed=false]{opacity:.5;text-decoration:line-through}
main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
article{background:white;border-radius:8px;padding:8px}h2{font-size:1rem;margin:4px 12px}
canvas{width:100%;height:260px;display:block}input{flex:1;min-width:90px}output{font-variant-numeric:tabular-nums}
@media(max-width:720px){main{grid-template-columns:1fr}}
</style><h1>悬停策略回放</h1><p>目标 (0, 0, 5 m) · 初始 X 偏移 DXVALUE m · 点击轮次显示或隐藏</p>
<nav id="legend"></nav><section><button id="play">播放</button><input id="seek" type="range" min="0" step="1" value="0" aria-label="回放时间"><output id="clock"></output></section>
<main></main><script>
const runs=DATA, dt=0.02, visible=runs.map(()=>true);
const titles=[
  '俯视轨迹 · X / Y (m)', '水平偏移 (m)',
  '高度误差 (m)', '水平速度 (m/s)',
  'X 位置误差 (m)', 'Y 位置误差 (m)',
  'X 向速度 (m/s)', 'Y 向速度 (m/s)',
  '垂直速度 (m/s)', '横滚角 Roll (°)',
  '俯仰角 Pitch (°)', '偏航角 Yaw (°)'
];
const main=document.querySelector('main'), seek=document.querySelector('#seek'), play=document.querySelector('#play');
const end=Math.max(...runs.map(r=>r.rows.length-1));
seek.max=end;
const canvases=titles.map(title=>{
  const panel=document.createElement('article'), header=document.createElement('h2'), c=document.createElement('canvas');
  header.textContent=title; panel.append(header,c);main.append(panel);return c;
});
runs.forEach((r,i)=>{
  const b=document.createElement('button'); b.textContent=r.label;b.style.setProperty('--color',r.color);
  b.setAttribute('aria-pressed','true');
  b.onclick=()=>{visible[i]=!visible[i];b.setAttribute('aria-pressed',String(visible[i]));rebuild();};
  document.querySelector('#legend').append(b);
});
function point(row,i,k){
  if(k===0)return [row[0],row[1]];
  return [i*dt,k===1?Math.hypot(row[0],row[1]):row[k]];
}
let plots=[];
function rebuild(){
  plots=canvases.map((c,k)=>{
    const w=c.clientWidth,h=c.clientHeight,dpr=window.devicePixelRatio||1;
    c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);
    const layer=document.createElement('canvas');layer.width=c.width;layer.height=c.height;
    const ctx=layer.getContext('2d');ctx.scale(dpr,dpr);
    const l=59,r=w-16,t=12,b=h-36;
    let x0=0,x1=k?end*dt:0,y0=0,y1=0;
    runs.forEach((run,n)=>{if(visible[n])run.rows.forEach((row,i)=>{
      const [x,y]=point(row,i,k);x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
    });});
    if(k===0){
      const unit=Math.max((x1-x0)/(r-l),(y1-y0)/(b-t),0.001)*1.12;
      const cx=(x1+x0)/2,cy=(y1+y0)/2;
      x0=cx-unit*(r-l)/2;x1=cx+unit*(r-l)/2;y0=cy-unit*(b-t)/2;y1=cy+unit*(b-t)/2;
    }else{const pad=Math.max(y1-y0,0.002)*0.08;y1+=pad;if(k===2 || k>=4)y0-=pad;}
    function X(v){return l+(v-x0)/(x1-x0||1)*(r-l);}
    function Y(v){return b-(v-y0)/(y1-y0||1)*(b-t);}
    ctx.font='11px system-ui';ctx.fillStyle='#506171';ctx.strokeStyle='#dbe1e7';
    for(let j=0;j<=4;j++){
      const f=j/4,x=l+f*(r-l),y=b-f*(b-t);
      ctx.beginPath();ctx.moveTo(x,t);ctx.lineTo(x,b);ctx.moveTo(l,y);ctx.lineTo(r,y);ctx.stroke();
      ctx.textAlign='center';ctx.fillText(Number((x0+f*(x1-x0)).toPrecision(3)),x,b+15);
      ctx.textAlign='right';ctx.fillText(Number((y0+f*(y1-y0)).toPrecision(3)),l-5,y+4);
    }
    ctx.textAlign='center';ctx.fillText(k?'时间 (s)':'X (m)',(l+r)/2,h-4);
    runs.forEach((run,n)=>{if(!visible[n])return;
      ctx.strokeStyle=run.color;ctx.lineWidth=1.7;ctx.beginPath();
      run.rows.forEach((row,i)=>{const [x,y]=point(row,i,k);if(i)ctx.lineTo(X(x),Y(y));else ctx.moveTo(X(x),Y(y));});ctx.stroke();
    });
    if(k===0){ctx.fillStyle='#111';ctx.font='bold 17px system-ui';ctx.fillText('×',X(0),Y(0)+5);}
    return {layer,X,Y,dpr};
  });
  draw();
}
function draw(){
  const i=Number(seek.value);
  document.querySelector('#clock').textContent=(i*dt).toFixed(2)+' / '+(end*dt).toFixed(2)+' s';
  plots.forEach(({layer,X,Y,dpr},k)=>{
    const ctx=canvases[k].getContext('2d');ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,layer.width,layer.height);
    ctx.drawImage(layer,0,0);ctx.scale(dpr,dpr);
    runs.forEach((run,n)=>{if(!visible[n]||i>=run.rows.length)return;
      const [x,y]=point(run.rows[i],i,k);ctx.fillStyle=run.color;ctx.beginPath();ctx.arc(X(x),Y(y),4,0,2*Math.PI);ctx.fill();});
  });
}
let timer=null;
function pause(){clearInterval(timer);timer=null;play.textContent='播放';}
play.onclick=()=>{if(timer!==null){pause();return;}
  if(+seek.value===end)seek.value=0;
  play.textContent='暂停';const start=performance.now(),initial=+seek.value;
  timer=setInterval(()=>{seek.value=Math.min(end,initial+Math.floor((performance.now()-start)/(1000*dt)));draw();if(+seek.value>=end)pause();},30);
};
seek.oninput=()=>{pause();draw();};window.addEventListener('resize',rebuild);rebuild();
</script></html>"""


def render(series, output, dx=0.5):
    payload = []
    for label, obs, color in series:
        speed = np.hypot(obs[:, 6], obs[:, 7])
        rows = np.column_stack((
            obs[:, :3], speed, obs[:, 0:2], obs[:, 6:9],
            np.rad2deg(obs[:, [5, 4, 3]]),
        ))
        payload.append(dict(label=label, color=color, rows=rows.astype(float).round(7).tolist()))
        if len(obs) == 2001:
            xy = np.hypot(obs[-250:, 0], obs[-250:, 1]).max()
            print(f"{label} | peaks in (35, 40] s: XY {xy:.4f} m, speed {speed[-250:].max():.4f} m/s")
        else:
            print(f"{label} 在 {(len(obs) - 1) * DT:.2f} s 结束")
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(PAGE.replace("DXVALUE", escape(f"{dx:g}")).replace("DATA", data, 1), encoding="utf-8")
    print(output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="Optional single-run replay")
    parser.add_argument("--baseline", type=Path, help="Compare with a bias-corrected baseline")
    parser.add_argument("--dx", type=float, default=0.5)
    parser.add_argument("--runs-dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--include-v4-corrected", action="store_true")
    args = parser.parse_args()
    if args.baseline and not args.run:
        parser.error("--baseline requires a run")
    configs = []
    if args.run:
        if args.baseline:
            configs.append(("第四轮（减偏置）", args.baseline, True, "#be6b16"))
        name = args.run.name
        label = LABELS[RUNS.index(name)] if name in RUNS else name
        configs.append((label, args.run, False, COLORS[-1]))
        output = args.run / "evaluation" / f"hover_replay_dx_{args.dx:g}.html"
    else:
        configs.extend((label, args.runs_dir / name, False, color)
                       for label, name, color in zip(LABELS, RUNS, COLORS))
        output = args.runs_dir / f"hover_replay_all_dx_{args.dx:g}.html"
    if args.include_v4_corrected:
        configs.append(("第四轮（减偏置）", args.runs_dir / RUNS[3], True, "#be6b16"))
    for _, run, _, _ in configs:
        path = run / "best_model/best_model.zip"
        if not path.is_file():
            parser.error(f"找不到最佳模型：{path}")
    series = [(label, rollout(run, corrected, args.dx), color) for label, run, corrected, color in configs]
    render(series, output, args.dx)


if __name__ == "__main__":
    main()
