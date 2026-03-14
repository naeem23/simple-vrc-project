# ROS 2 Humble with Gazebo for Voice-Controlled Robot Project
FROM osrf/ros:humble-desktop-full

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV TURTLEBOT3_MODEL=burger

# Install essential packages
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-colcon-common-extensions \
    ros-humble-gazebo-ros-pkgs \
    ros-humble-turtlebot3 \
    ros-humble-turtlebot3-simulations \
    ros-humble-turtlebot3-gazebo \
    ros-humble-navigation2 \
    ros-humble-nav2-bringup \
    nano \
    vim \
    git \
    wget \
    curl \
    unzip \
    pulseaudio \
    alsa-utils \
    portaudio19-dev \
    python3-pyaudio \
    ffmpeg \
    sox \
    libsox-fmt-all \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages
RUN pip3 install --no-cache-dir \
    vosk==0.3.45 \
    sounddevice==0.4.6 \
    numpy \
    scipy \
    soundfile \
    pydub \
    requests

# Create workspace directories
RUN mkdir -p /root/simple_vrc_ws/src \
             /root/simple_vrc_ws/data/input \
             /root/simple_vrc_ws/data/input/processed \
             /root/simple_vrc_ws/logs

# Download Vosk language model
RUN mkdir -p /root/vosk-models && \
    cd /root/vosk-models && \
    wget --progress=dot:mega https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip && \
    unzip -q vosk-model-small-en-us-0.15.zip && \
    rm vosk-model-small-en-us-0.15.zip && \
    echo "Vosk model downloaded successfully"

# Copy and build the ROS 2 package
COPY src/simple_voice_control /root/simple_vrc_ws/src/simple_voice_control
RUN /bin/bash -c "source /opt/ros/humble/setup.bash && \
    cd /root/simple_vrc_ws && \
    colcon build --symlink-install"

# Source everything in bashrc
RUN echo "source /opt/ros/humble/setup.bash" >> /root/.bashrc && \
    echo "source /root/simple_vrc_ws/install/setup.bash" >> /root/.bashrc && \
    echo "export TURTLEBOT3_MODEL=burger" >> /root/.bashrc && \
    echo "export GAZEBO_MODEL_PATH=/opt/ros/humble/share/turtlebot3_gazebo/models" >> /root/.bashrc

WORKDIR /root/simple_vrc_ws

CMD ["/bin/bash"]