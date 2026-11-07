VID = "/root/.claude/uploads/3d2cfe43-ecd7-576c-8584-c31c704c1391/f19c7097-VID-20261106-WA0034.mp4"
FPS = 30
W, H = 1080, 1920
# moments where a new scene "lands" (end of the original wipe transitions)
LANDINGS = [1.90, 5.23, 8.70, 11.20, 17.70, 20.50, 24.67, 32.40, 34.90, 39.03, 44.60,
            49.03, 53.60, 58.53, 63.33, 68.67, 72.43, 78.30, 84.40, 86.23, 91.60]
# frames where the old white top-left badge logo is visible: (start_frame, end_frame_exclusive)
BADGE_SEGS = [(269, 325), (613, 739), (1053, 1160), (1467, 1597), (2058, 2172), (2181, 2338), (2347, 2531)]
OPEN_END = 58          # opening cream scene with big logo: frames [0, OPEN_END)
END_START = 2736       # end card with big logo: frames [END_START, end)
PHOTO_IN, PHOTO_OUT = 78.45, 84.33   # inserted photo card (seconds)
