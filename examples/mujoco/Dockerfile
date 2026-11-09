FROM peasant98/jparse:latest

USER root

# Upgrade pip/setuptools so modern wheels resolve cleanly on Python 3.8.
RUN pip3 install --no-cache-dir "pip>=24.0" "setuptools>=68" "wheel"

# MuJoCo Python bindings. Pin to a known-good 3.x release that still ships
# manylinux wheels for Python 3.8.
RUN pip3 install --no-cache-dir "mujoco==3.2.3" "glfw>=2.6"

# MuJoCo Menagerie ships the Franka Panda model + its scene.xml wrapper.
RUN git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie /opt/mujoco_menagerie \
    && rm -rf /opt/mujoco_menagerie/.git

# Wrapper scene that adds a draggable mocap target sphere next to the Panda.
COPY scene_with_target.xml /opt/mujoco_menagerie/franka_emika_panda/scene_with_target.xml

# Velocity-control API + interactive demo + circle-trajectory demo.
# /opt is on PYTHONPATH so `import arm_velocity` works from anywhere.
COPY models                    /opt/models
COPY jparse_core.py            /opt/jparse_core.py
COPY arm_velocity.py           /opt/arm_velocity.py
COPY interactive_demo.py       /opt/interactive_demo.py
COPY circle_traj.py            /opt/circle_traj.py
COPY run_panda.sh              /usr/local/bin/run_panda
COPY run_circle.sh             /usr/local/bin/run_circle
ENV PYTHONPATH=/opt:${PYTHONPATH}
RUN chmod +x /usr/local/bin/run_panda /usr/local/bin/run_circle

# Desktop launchers — interactive demo + circle trajectory demo.
RUN mkdir -p /etc/skel/Desktop && cat > /etc/skel/Desktop/franka-jparse.desktop <<'EOF'
[Desktop Entry]
Version=1.0
Name=Franka J-PARSE (MuJoCo)
Comment=Interactive J-PARSE resolved-rate control of a Franka Panda in MuJoCo
Exec=mate-terminal -- bash -lc "run_panda; exec bash"
Icon=applications-engineering
Terminal=false
Type=Application
Categories=Education;Science;
StartupNotify=true
EOF
RUN cat > /etc/skel/Desktop/franka-circle.desktop <<'EOF'
[Desktop Entry]
Version=1.0
Name=Franka Circle Trajectory (MuJoCo)
Comment=Circle tracking with J-PARSE resolved-rate control
Exec=mate-terminal -- bash -lc "run_circle; exec bash"
Icon=applications-engineering
Terminal=false
Type=Application
Categories=Education;Science;
StartupNotify=true
EOF
RUN cat > /etc/skel/Desktop/puma560-jparse.desktop <<'EOF'
[Desktop Entry]
Version=1.0
Name=PUMA 560 J-PARSE (MuJoCo)
Comment=Interactive J-PARSE resolved-rate control of a Unimation PUMA 560 in MuJoCo
Exec=mate-terminal -- bash -lc "run_panda --robot puma560; exec bash"
Icon=applications-engineering
Terminal=false
Type=Application
Categories=Education;Science;
StartupNotify=true
EOF
RUN chmod +x /etc/skel/Desktop/franka-jparse.desktop /etc/skel/Desktop/puma560-jparse.desktop \
                /etc/skel/Desktop/franka-circle.desktop \
    && rm -f /etc/skel/Desktop/panda-jparse.desktop \
    && mkdir -p /root/Desktop /home/ubuntu/Desktop \
    && cp /etc/skel/Desktop/franka-jparse.desktop /etc/skel/Desktop/franka-circle.desktop \
          /etc/skel/Desktop/puma560-jparse.desktop /root/Desktop/ \
    && cp /etc/skel/Desktop/franka-jparse.desktop /etc/skel/Desktop/franka-circle.desktop \
          /etc/skel/Desktop/puma560-jparse.desktop /home/ubuntu/Desktop/ \
    && rm -f /root/Desktop/panda-jparse.desktop /home/ubuntu/Desktop/panda-jparse.desktop \
    && chown -R ubuntu:ubuntu /home/ubuntu/Desktop 2>/dev/null || true
