"""MLabs RC: local neural depth + ultrasonic + supervised controls."""
import os
os.environ['SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS']='1'
import argparse
import math
import socket
import threading
import time
import urllib.request
import cv2
import numpy as np
import pygame
from pygame._sdl2 import controller
from depth_ai import worker, MODEL_IDS, ROI_X, ROI_Y
from planner import (ESC_NEUTRAL as IDLE, STEER_CENTER as CENTER,
                     STOP_CM, CLEAR_CM, auto_throttle, manual_throttle,
                     steering_target)

CAR=('192.168.4.1',4210)
MAX_AI_AGE=.35
MAX_VIDEO_AGE=.35
STEERING_SIGN=1  # Change to -1 if steering is reversed.

def camera_worker(state, stop, flip):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while not stop.is_set():
        try:
            with opener.open("http://192.168.4.200:81/stream", timeout=2) as response:
                buf = bytearray()
                while not stop.is_set():
                    chunk = response.read1(8192)
                    if not chunk:
                        raise OSError('Stream ended')
                    buf.extend(chunk)
                    while True:
                        start = buf.find(b'\xff\xd8')
                        if start < 0:
                            buf[:] = buf[-1:]
                            break
                        if start:
                            del buf[:start]
                        end = buf.find(b'\xff\xd9', 2)
                        if end < 0:
                            if len(buf) > 2_000_000:
                                buf.clear()
                            break
                        jpg = bytes(buf[:end+2])
                        del buf[:end+2]
                        frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            if flip != 'none':
                                frame = cv2.flip(frame, {'horizontal': 1, 'vertical': 0, 'rotate': -1}[flip])
                            state['video'] = (frame, time.monotonic())
        except (OSError, ValueError, cv2.error) as exc:
            if not stop.is_set():
                print('Camera reconnecting:', exc)
                stop.wait(0.5)


def trigger(pad,axis):
    v=max(0.,min(1.,pad.get_axis(axis)/32767.))
    return max(0.,(v-.05)/.95)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--drive',action='store_true',help='Enable motor outputs. Default is stationary preview.')
    parser.add_argument('--model',choices=MODEL_IDS,default='indoor-base')
    parser.add_argument('--input-size',type=int,choices=(280,392,518),default=392)
    parser.add_argument('--camera-flip', choices=['horizontal','vertical','rotate','none'], default='horizontal', help='Correct camera orientation before display AND AI inference.')
    args=parser.parse_args()
    pygame.init();controller.init()
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 0))  # Bind before recvfrom; required by Windows Winsock.
    sock.setblocking(False)
    stop=threading.Event();state={'ai_status':'Loading neural model'};pad=None;telemetry=None
    window='MLabs | Neural driving V2.9 | Camera-first'
    try:
        ids=[i for i in range(controller.get_count()) if controller.is_controller(i)]
        if not ids:
            print('Connect PS5 controller and restart.');return
        pad=controller.Controller(ids[0]);clock=pygame.time.Clock()
        threading.Thread(target=camera_worker,args=(state,stop,args.camera_flip),daemon=True).start()
        threading.Thread(target=worker,args=(state,stop,args.model,args.input_size),daemon=True).start()
        cv2.namedWindow(window,cv2.WINDOW_NORMAL);cv2.resizeWindow(window,960,760)
        mode='M';mode_since=time.monotonic();manual_ready=False;auto_permit=False
        stopped=True; stop_reason="startup"; previous_cross=False; previous_square=False; was_moving=False
        steer_out=CENTER
        print('Startup STOP | Circle: STOP | Cross: select AI (hold L1) | Square: manual | Q quit')
        print('MOTOR ENABLED' if args.drive else 'PREVIEW: motor stays neutral. Use --drive after checks.')
        while True:
            pygame.event.pump();pygame.event.clear()
            if not pad.attached():break
            circle=bool(pad.get_button(pygame.CONTROLLER_BUTTON_B))
            cross=bool(pad.get_button(pygame.CONTROLLER_BUTTON_A))
            square=bool(pad.get_button(pygame.CONTROLLER_BUTTON_X))
            l1=bool(pad.get_button(pygame.CONTROLLER_BUTTON_LEFTSHOULDER))
            r=trigger(pad,pygame.CONTROLLER_AXIS_TRIGGERRIGHT)
            l=trigger(pad,pygame.CONTROLLER_AXIS_TRIGGERLEFT)
            x=max(-1.,min(1.,pad.get_axis(pygame.CONTROLLER_AXIS_LEFTX)/32767.))
            if abs(x)<.05:x=0.
            while True:
                try:
                    msg,src=sock.recvfrom(128)
                    if src!=CAR:continue
                    tag,d,t,s,b,m=msg.decode('ascii').split(',')
                    value=float(d)
                    if tag=='T28' and m in ('M','A') and math.isfinite(value) and (value==-1 or 2<=value<=400):
                        telemetry=(value,int(t),int(s),bool(int(b)),m,time.monotonic())
                except BlockingIOError:break
                except OSError as exc:
                    if getattr(exc, "winerror", None) not in (10054,10051,10065):raise
                    telemetry=None;break
                except (ValueError,UnicodeError):continue
            now=time.monotonic();fresh=telemetry is not None and now-telemetry[5]<.30
            video=state.get('video');live=video is not None and now-video[1]<MAX_VIDEO_AGE
            ai=state.get('ai');ai_live=ai is not None and now-ai[3]<MAX_AI_AGE
            decision=ai[0] if ai_live else None
            decision_name=('hard left','left','straight','right','hard right')[decision] if decision is not None else 'STOP / uncertain'
            dist=telemetry[0] if fresh else -1
            # Stop is latched; releasing Circle does not restart the car.
            if circle:
                stopped=True;stop_reason="Circle";auto_permit=False;manual_ready=False
            elif cross and not previous_cross and r==0 and l==0:
                stopped=False;mode='A';mode_since=now;auto_permit=False;manual_ready=False
            elif square and not previous_square and r==0 and l==0:
                stopped=False;mode='M';mode_since=now;auto_permit=False;manual_ready=False
            previous_cross=cross;previous_square=square
            # After motion, loss of vision/telemetry requires an explicit restart.
            if not stopped and was_moving and (not fresh or not live or (mode=='A' and not ai_live)):
                stopped=True;auto_permit=False;manual_ready=False
                stop_reason='telemetry lost' if not fresh else 'video lost' if not live else 'AI stale'
            # A real close echo latches STOP; losing the echo is not permission to
            # continue. Use Square and supervised manual reverse to recover.
            if not stopped and mode=='A' and fresh and 0<=dist<STOP_CM:
                stopped=True;auto_permit=False;manual_ready=False
                stop_reason='front obstacle - Square to reverse manually'
            wire_mode='M' if stopped else mode
            ack=fresh and telemetry[4]==wire_mode and not telemetry[3]
            t=IDLE;s=CENTER
            if stopped:
                status=f'STOPPED ({stop_reason}) | Cross AI / Square manual'
            elif mode=='A':
                if not fresh: reason='No C3 telemetry'
                elif not live: reason='Camera disconnected / stale'
                elif ai is None: reason=state['ai_status']
                elif not ai_live: reason='AI inference too slow / stale'
                elif 0<=dist<STOP_CM: reason=f'Obstacle within {STOP_CM} cm'
                elif decision is None: reason='AI uncertain: no clear corridor'
                elif r>0 or l>0: reason='Release R2 and L2'
                elif not l1: reason='Hold L1 to permit autonomous driving'
                else: reason=None
                if reason is not None:
                    auto_permit=False;status='AI waiting: '+reason
                elif not auto_permit and 0<=dist<CLEAR_CM:
                    status=f'AI waiting: needs at least {CLEAR_CM} cm clear'
                else:
                    auto_permit=True
                    if ack and now-mode_since>=.5:
                        t=auto_throttle(dist,decision,ai[1][decision])
                        target=steering_target(decision,STEERING_SIGN)
                        s=round(steer_out+max(-90,min(90,target-steer_out))) if t!=IDLE else CENTER
                        status=('AI camera-only creep: ' if dist==-1 else 'AI driving: ')+decision_name if t!=IDLE else 'AI: creep inhibited'
                    else:status='AI waiting: C3 neutral / obstacle latch'
            else:
                if not fresh or not live:manual_ready=False
                elif r==0 and l==0 and now-mode_since>=.5 and ack:manual_ready=True
                status='MANUAL waiting: release triggers / check link'
                if manual_ready and fresh and live and ack:
                    s=round(CENTER+STEERING_SIGN*500*x)
                    t=manual_throttle(r,l)
                    status='MANUAL: reverse/brake' if t<IDLE else 'MANUAL: forward' if t>IDLE else 'MANUAL: neutral'
                    if t>IDLE and 0<=dist<STOP_CM:t=IDLE;status='MANUAL: front obstacle - neutral'
            steer_out=s
            actual_t=t if args.drive else IDLE
            actual_s=s if args.drive else CENTER
            if actual_t!=IDLE:was_moving=True
            try:
                sock.sendto(f'V28,{wire_mode},{actual_t},{actual_s}'.encode('ascii'),CAR)
            except OSError as exc:
                telemetry=None;auto_permit=False;manual_ready=False
                if was_moving:stopped=True;stop_reason='UDP failure'
                status='UDP send failed: check MLabs-RC Wi-Fi'
            frame=cv2.resize(video[0],(480,360)) if live else np.zeros((360,480,3),np.uint8)
            heat=cv2.resize(ai[2],(480,360)) if ai is not None and ai[2] is not None else np.zeros_like(frame)
            for panel in (frame,heat):
                for i in range(5):
                    a=ROI_X[0]+(ROI_X[1]-ROI_X[0])*i/5
                    b=ROI_X[0]+(ROI_X[1]-ROI_X[0])*(i+1)/5
                    colour=(0,255,90) if i==decision else (225,225,225)
                    cv2.rectangle(panel,(int(a*480),int(ROI_Y[0]*360)),(int(b*480),int(ROI_Y[1]*360)),colour,2 if i==decision else 1)
            canvas=np.zeros((600,960,3),np.uint8);canvas[0:360,:480]=frame;canvas[0:360,480:]=heat
            cv2.putText(canvas,'FPV',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            cv2.putText(canvas,'AI ESTIMATED DEPTH (m)'+(' / STALE' if not ai_live else ''),(490,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            scores=' / '.join(f'{lane.clearance:.2f}' for lane in ai[1]) if ai else '--'
            lines=[('DRIVE' if args.drive else 'PREVIEW (motor neutral)')+' | '+status,
                   f'AI: {decision_name} | estimated lane clearance (m): {scores}',
                   (f'Inference: {ai[4]*1000:.0f} ms | estimate age: {(now-ai[3])*1000:.0f} ms' if ai else state['ai_status'][:100]),
                   f'Ultrasonic: {dist:.1f} cm' if dist>=0 else ('Ultrasonic: no echo | camera-only creep' if fresh else 'Ultrasonic: telemetry lost'),
                   f'ESC / steering actual command: {telemetry[1]} / {telemetry[2]} us' if fresh else 'No C3 telemetry',
                   'Circle STOP | Cross AI (hold L1) | Square manual | Q quit']
            for i,line in enumerate(lines):
                cv2.putText(canvas,line,(12,390+i*36),cv2.FONT_HERSHEY_SIMPLEX,.63,(220,230,230),2,cv2.LINE_AA)
            cv2.imshow(window,canvas)
            if cv2.waitKey(1)&0xff in (ord('q'),27):break
            if cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:break
            clock.tick(45)
    except KeyboardInterrupt:pass
    finally:
        stop.set()
        for _ in range(5):
            try:sock.sendto(f'V28,M,{IDLE},{CENTER}'.encode('ascii'),CAR)
            except OSError:pass
            time.sleep(.02)
        sock.close()
        if pad is not None:pad.quit()
        pygame.quit();cv2.destroyAllWindows()

if __name__=='__main__':main()
