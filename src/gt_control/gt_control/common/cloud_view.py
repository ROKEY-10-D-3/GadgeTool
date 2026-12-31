"""스캔 결과(cloud.ply)를 브라우저에서 돌려 보는 3D 화면(cloud.html)으로 바꾼다. 로봇과 인터넷이 없어도 된다.

  python3 -m gt_control.common.cloud_view 스캔폴더

마우스 왼쪽 = 돌리기, 오른쪽 = 옮기기, 휠 = 확대. 빨강 x, 초록 y, 파랑 z 축은 로봇 받침대에서 시작하고 길이가 20cm다."""
import base64
import json
import os
import sys

import numpy as np

PAGE = """<!doctype html><meta charset=utf-8><title>작업장 3D</title>
<body style="margin:0;overflow:hidden;background:#1b1e24;color:#ddd;font:15px sans-serif"><canvas id=c style="display:block"></canvas>
<div style="position:fixed;left:14px;top:12px;line-height:1.6;pointer-events:none;text-shadow:0 0 4px #000">INFO<br>왼쪽 끌기 돌리기, 오른쪽 끌기 옮기기, 휠 확대<br>
<span style="color:#f55">x</span> <span style="color:#5d5">y</span> <span style="color:#68f">z</span> 축 20cm, 바닥 격자 10cm, 주황 상자는 물체</div><script>
const raw=Uint8Array.from(atob("DATA"),c=>c.charCodeAt(0)),N=COUNT,P=new Float32Array(raw.buffer,0,N*3),C=new Uint8Array(raw.buffer,N*12,N*3),L=LINES;
const cv=document.getElementById('c'),g=cv.getContext('webgl');let yaw=-2.2,pitch=.7,dist=1.6,at=[.4,-.05,.1];
const sh=(t,s)=>{const o=g.createShader(t);g.shaderSource(o,s);g.compileShader(o);return o},pr=g.createProgram();
g.attachShader(pr,sh(g.VERTEX_SHADER,'attribute vec3 p,c;uniform mat4 m;uniform float s;varying vec3 v;void main(){gl_Position=m*vec4(p,1.);gl_PointSize=clamp(s/gl_Position.w,1.5,14.);v=c;}'));
g.attachShader(pr,sh(g.FRAGMENT_SHADER,'precision mediump float;varying vec3 v;void main(){gl_FragColor=vec4(v,1.);}'));g.linkProgram(pr);g.useProgram(pr);g.enable(g.DEPTH_TEST);
const buf=d=>{const b=g.createBuffer();g.bindBuffer(g.ARRAY_BUFFER,b);g.bufferData(g.ARRAY_BUFFER,d,g.STATIC_DRAW);return b};
const pb=buf(P),cb=buf(C),lp=buf(new Float32Array(L.flatMap(l=>l.slice(0,6)))),lc=buf(new Float32Array(L.flatMap(l=>[...l.slice(6),...l.slice(6)])));
const ap=g.getAttribLocation(pr,'p'),ac=g.getAttribLocation(pr,'c');g.enableVertexAttribArray(ap);g.enableVertexAttribArray(ac);
const sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],unit=a=>{const n=Math.hypot(...a);return a.map(x=>x/n)};
let X,Y;function draw(){const w=cv.width=innerWidth,h=cv.height=innerHeight;g.viewport(0,0,w,h);g.clearColor(.106,.118,.141,1);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);
const e=[at[0]+dist*Math.cos(pitch)*Math.cos(yaw),at[1]+dist*Math.cos(pitch)*Math.sin(yaw),at[2]+dist*Math.sin(pitch)],Z=unit(sub(e,at));X=unit(cross([0,0,1],Z));Y=cross(Z,X);
const f=1.6,a=f*h/w,n=.02,r=20,k=(r+n)/(n-r),q=2*r*n/(n-r),t=[-dot(X,e),-dot(Y,e),-dot(Z,e)],m=[];
for(let i=0;i<3;i++)m.push(a*X[i],f*Y[i],k*Z[i],-Z[i]);m.push(a*t[0],f*t[1],k*t[2]+q,-t[2]);
g.uniformMatrix4fv(g.getUniformLocation(pr,'m'),false,m);g.uniform1f(g.getUniformLocation(pr,'s'),h*.0062);
g.bindBuffer(g.ARRAY_BUFFER,pb);g.vertexAttribPointer(ap,3,g.FLOAT,false,0,0);g.bindBuffer(g.ARRAY_BUFFER,cb);g.vertexAttribPointer(ac,3,g.UNSIGNED_BYTE,true,0,0);g.drawArrays(g.POINTS,0,N);
g.bindBuffer(g.ARRAY_BUFFER,lp);g.vertexAttribPointer(ap,3,g.FLOAT,false,0,0);g.bindBuffer(g.ARRAY_BUFFER,lc);g.vertexAttribPointer(ac,3,g.FLOAT,false,0,0);g.drawArrays(g.LINES,0,L.length*2);}
onresize=draw;oncontextmenu=e=>e.preventDefault();onmousemove=e=>{if(!e.buttons)return;if(e.buttons&1){yaw-=e.movementX*.006;pitch=Math.max(-1.5,Math.min(1.5,pitch+e.movementY*.006))}else for(let i=0;i<3;i++)at[i]+=(-X[i]*e.movementX+Y[i]*e.movementY)*dist*.0013;draw()};
addEventListener('wheel',e=>{dist=Math.max(.15,Math.min(6,dist*Math.exp(e.deltaY*.001)));draw()});draw();</script>"""


def lines(found):
    """축, 바닥 격자, 물체 상자의 선분 [x0 y0 z0 x1 y1 z1 r g b], m"""
    out = [[0, 0, 0, .2, 0, 0, 1, .3, .3], [0, 0, 0, 0, .2, 0, .3, .9, .3], [0, 0, 0, 0, 0, .2, .4, .5, 1]]
    z = found["bench"]["height"] / 1000
    out += [[x / 10, -.6, z, x / 10, .5, z, .3, .33, .4] for x in range(-2, 10)]
    out += [[-.2, y / 10, z, .9, y / 10, z, .3, .33, .4] for y in range(-6, 6)]
    for o in found["objects"]:
        c = np.array([o["low"], o["high"]]) / 1000
        for i in range(8):
            for k in range(3):
                if not i >> k & 1:
                    a, b = ([float(c[(j >> n) & 1][n]) for n in range(3)] for j in (i, i | 1 << k))
                    out.append([*a, *b, 1, .6, .1])
    return out


def save_ply(file, P, C):
    """점(mm)과 색(BGR)을 m 단위의 PLY로 저장한다."""
    with open(file, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        row = np.zeros(len(P), [("p", "<f4", 3), ("c", "u1", 3)])
        row["p"], row["c"] = P / 1000, C[:, ::-1]
        f.write(row.tobytes())


def convert(folder):
    with open(f"{folder}/cloud.ply", "rb") as f:
        head, body = f.read().split(b"end_header\n", 1)
    n = int(head.split(b"element vertex ")[1].split()[0])
    row = np.frombuffer(body, [("p", "<f4", 3), ("c", "u1", 3)], n)
    with open(f"{folder}/scene.json") as f:
        found = json.load(f)
    info = f"점 {n:,}개, 책상 높이 {found['bench']['height']}mm" + (f", 걸이판 기울기 {found['rack']['lean']}도" if "rack" in found else "")
    data = base64.b64encode(row["p"].tobytes() + row["c"].tobytes()).decode()
    page = PAGE.replace("INFO", info).replace("COUNT", str(n)).replace("L=LINES", "L=" + json.dumps(lines(found))).replace("DATA", data)
    with open(f"{folder}/cloud.html", "w") as f:
        f.write(page)
    return f"{folder}/cloud.html"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.stdout.write(convert(os.path.expanduser(sys.argv[1])) + "\n")
