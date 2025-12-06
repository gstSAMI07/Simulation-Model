# LAG
# NO. OF VEHICLES IN SIGNAL CLASS
# stops not used
# DISTRIBUTION
# BUS TOUCHING ON TURNS
# Distribution using python class

# *** IMAGE XY COOD IS TOP LEFT
import random
import math
import time
import threading
# from vehicle_detection import detection
import pygame
import sys
import os

# options = {
#    'model': './cfg/yolo.cfg',     # specifying the path of model
#    'load': './bin/yolov2.weights',   # weights
#    'threshold': 0.3     # minimum confidence factor to create a box, greater than 0.3 good
# }

# tfnet = TFNet(options)    # READ ABOUT TFNET

# Default values of signal times
default_red = 150
default_yellow = 5
default_green = 20
default_minimum = 10
default_maximum = 60

signals = []
no_of_signals = 4
sim_time = 300  # change this to change time of simulation
time_elapsed = 0

current_green = 0  # Indicates which signal is green
next_green = (current_green + 1) % no_of_signals
current_yellow = 0  # Indicates whether yellow signal is on or off

# Average times for vehicles to pass the intersection
car_time = 2
bike_time = 1
rickshaw_time = 2.25
bus_time = 2.5
truck_time = 2.5

# Count of cars at a traffic signal
no_of_cars = 0
no_of_bikes = 0
no_of_buses = 0
no_of_trucks = 0
no_of_rickshaws = 0
no_of_lanes = 2

# Red signal time at which cars will be detected at a signal
detection_time = 5

speeds = {'car': 2.25, 'bus': 1.8, 'truck': 1.8, 'rickshaw': 2, 'bike': 2.5}  # average speeds of vehicles

# Coordinates of start
x = {'right': [0, 0, 0], 'down': [755, 727, 697], 'left': [1400, 1400, 1400], 'up': [602, 627, 657]}
y = {'right': [348, 370, 398], 'down': [0, 0, 0], 'left': [498, 466, 436], 'up': [800, 800, 800]}

vehicles = {'right': {0: [], 1: [], 2: [], 'crossed': 0}, 'down': {0: [], 1: [], 2: [], 'crossed': 0},
            'left': {0: [], 1: [], 2: [], 'crossed': 0}, 'up': {0: [], 1: [], 2: [], 'crossed': 0}}
vehicle_types = {0: 'car', 1: 'bus', 2: 'truck', 3: 'rickshaw', 4: 'bike'}
direction_numbers = {0: 'right', 1: 'down', 2: 'left', 3: 'up'}

# Coordinates of signal image, timer, and vehicle count
signal_coords = [(530, 230), (810, 230), (810, 570), (530, 570)]
signal_timer_coords = [(530, 210), (810, 210), (810, 550), (530, 550)]
vehicle_count_coords = [(480, 210), (880, 210), (880, 550), (480, 550)]
vehicle_count_texts = ["0", "0", "0", "0"]

# Coordinates of stop lines
stop_lines = {'right': 590, 'down': 330, 'left': 800, 'up': 535}
default_stop = {'right': 580, 'down': 320, 'left': 810, 'up': 545}
stops = {'right': [580, 580, 580], 'down': [320, 320, 320], 'left': [810, 810, 810], 'up': [545, 545, 545]}

mid = {'right': {'x': 705, 'y': 445}, 'down': {'x': 695, 'y': 450}, 'left': {'x': 695, 'y': 425},
       'up': {'x': 695, 'y': 400}}
rotation_angle = 3

# Gap between vehicles
gap = 15  # stopping gap
gap2 = 15  # moving gap

pygame.init()
simulation = pygame.sprite.Group()


class TrafficSignal:
    def __init__(self, red, yellow, green, minimum, maximum):
        self.red = red
        self.yellow = yellow
        self.green = green
        self.minimum = minimum
        self.maximum = maximum
        self.signal_text = "30"
        self.total_green_time = 0


class Vehicle(pygame.sprite.Sprite):
    def __init__(self, lane, vehicle_class, direction_number, direction, will_turn):
        pygame.sprite.Sprite.__init__(self)
        self.lane = lane
        self.vehicle_class = vehicle_class
        self.speed = speeds[vehicle_class]
        self.direction_number = direction_number
        self.direction = direction
        self.x = x[direction][lane]
        self.y = y[direction][lane]
        self.crossed = 0
        self.will_turn = will_turn
        self.turned = 0
        self.rotate_angle = 0
        vehicles[direction][lane].append(self)
        # self.stop = stops[direction][lane]
        self.index = len(vehicles[direction][lane]) - 1
        path = "images/" + direction + "/" + vehicle_class + ".png"
        self.original_image = pygame.image.load(path)
        self.current_image = pygame.image.load(path)

        if direction == 'right':
            if len(vehicles[direction][lane]) > 1 and vehicles[direction][lane][self.index - 1].crossed == 0:
                self.stop = vehicles[direction][lane][self.index - 1].stop - vehicles[direction][lane][
                    self.index - 1].current_image.get_rect().width - gap
            else:
                self.stop = default_stop[direction]
            # Set new starting and stopping coordinate
            temp = self.current_image.get_rect().width + gap
            x[direction][lane] -= temp
            stops[direction][lane] -= temp
        elif direction == 'left':
            if len(vehicles[direction][lane]) > 1 and vehicles[direction][lane][self.index - 1].crossed == 0:
                self.stop = vehicles[direction][lane][self.index - 1].stop + vehicles[direction][lane][
                    self.index - 1].current_image.get_rect().width + gap
            else:
                self.stop = default_stop[direction]
            temp = self.current_image.get_rect().width + gap
            x[direction][lane] += temp
            stops[direction][lane] += temp
        elif direction == 'down':
            if len(vehicles[direction][lane]) > 1 and vehicles[direction][lane][self.index - 1].crossed == 0:
                self.stop = vehicles[direction][lane][self.index - 1].stop - vehicles[direction][lane][
                    self.index - 1].current_image.get_rect().height - gap
            else:
                self.stop = default_stop[direction]
            temp = self.current_image.get_rect().height + gap
            y[direction][lane] -= temp
            stops[direction][lane] -= temp
        elif direction == 'up':
            if len(vehicles[direction][lane]) > 1 and vehicles[direction][lane][self.index - 1].crossed == 0:
                self.stop = vehicles[direction][lane][self.index - 1].stop + vehicles[direction][lane][
                    self.index - 1].current_image.get_rect().height + gap
            else:
                self.stop = default_stop[direction]
            temp = self.current_image.get_rect().height + gap
            y[direction][lane] += temp
            stops[direction][lane] += temp
        simulation.add(self)

    def render(self, screen):
        screen.blit(self.current_image, (self.x, self.y))

    def move(self):
        if self.direction == 'right':
            if self.crossed == 0 and self.x + self.current_image.get_rect().width > stop_lines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if self.will_turn == 1:
                if self.crossed == 0 or self.x + self.current_image.get_rect().width < mid[self.direction]['x']:
                    if (self.x + self.current_image.get_rect().width <= self.stop or (
                            current_green == 0 and current_yellow == 0) or self.crossed == 1) and (
                            self.index == 0 or self.x + self.current_image.get_rect().width < (
                            vehicles[self.direction][self.lane][self.index - 1].x - gap2) or
                            vehicles[self.direction][self.lane][self.index - 1].turned == 1):
                        self.x += self.speed
                else:
                    if self.turned == 0:
                        self.rotate_angle += rotation_angle
                        self.current_image = pygame.transform.rotate(self.original_image, -self.rotate_angle)
                        self.x += 2
                        self.y += 1.8
                        if self.rotate_angle == 90:
                            self.turned = 1
                    else:
                        if self.index == 0 or self.y + self.current_image.get_rect().height < (
                                vehicles[self.direction][self.lane][
                                    self.index - 1].y - gap2) or self.x + self.current_image.get_rect().width < (
                                vehicles[self.direction][self.lane][self.index - 1].x - gap2):
                            self.y += self.speed
            else:
                if (self.x + self.current_image.get_rect().width <= self.stop or self.crossed == 1 or (
                        current_green == 0 and current_yellow == 0)) and (
                        self.index == 0 or self.x + self.current_image.get_rect().width < (
                        vehicles[self.direction][self.lane][self.index - 1].x - gap2) or (
                                vehicles[self.direction][self.lane][self.index - 1].turned == 1)):
                    self.x += self.speed

        elif self.direction == 'down':
            if self.crossed == 0 and self.y + self.current_image.get_rect().height > stop_lines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if self.will_turn == 1:
                if self.crossed == 0 or self.y + self.current_image.get_rect().height < mid[self.direction]['y']:
                    if (self.y + self.current_image.get_rect().height <= self.stop or (
                            current_green == 1 and current_yellow == 0) or self.crossed == 1) and (
                            self.index == 0 or self.y + self.current_image.get_rect().height < (
                            vehicles[self.direction][self.lane][self.index - 1].y - gap2) or
                            vehicles[self.direction][self.lane][self.index - 1].turned == 1):
                        self.y += self.speed
                else:
                    if self.turned == 0:
                        self.rotate_angle += rotation_angle
                        self.current_image = pygame.transform.rotate(self.original_image, -self.rotate_angle)
                        self.x -= 2.5
                        self.y += 2
                        if self.rotate_angle == 90:
                            self.turned = 1
                    else:
                        if self.index == 0 or self.x > (vehicles[self.direction][self.lane][self.index - 1].x +
                                                        vehicles[self.direction][self.lane][
                                                            self.index - 1].current_image.get_rect().width + gap2) or self.y < (
                                vehicles[self.direction][self.lane][self.index - 1].y - gap2):
                            self.x -= self.speed
            else:
                if (self.y + self.current_image.get_rect().height <= self.stop or self.crossed == 1 or (
                        current_green == 1 and current_yellow == 0)) and (
                        self.index == 0 or self.y + self.current_image.get_rect().height < (
                        vehicles[self.direction][self.lane][self.index - 1].y - gap2) or (
                                vehicles[self.direction][self.lane][self.index - 1].turned == 1)):
                    self.y += self.speed

        elif self.direction == 'left':
            if self.crossed == 0 and self.x < stop_lines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if self.will_turn == 1:
                if self.crossed == 0 or self.x > mid[self.direction]['x']:
                    if (self.x >= self.stop or (current_green == 2 and current_yellow == 0) or self.crossed == 1) and (
                            self.index == 0 or self.x > (
                            vehicles[self.direction][self.lane][self.index - 1].x + vehicles[self.direction][self.lane][
                        self.index - 1].current_image.get_rect().width + gap2) or vehicles[self.direction][self.lane][
                                self.index - 1].turned == 1):
                        self.x -= self.speed
                else:
                    if self.turned == 0:
                        self.rotate_angle += rotation_angle
                        self.current_image = pygame.transform.rotate(self.original_image, -self.rotate_angle)
                        self.x -= 1.8
                        self.y -= 2.5
                        if self.rotate_angle == 90:
                            self.turned = 1
                    else:
                        if self.index == 0 or self.y > (vehicles[self.direction][self.lane][self.index - 1].y +
                                                        vehicles[self.direction][self.lane][
                                                            self.index - 1].current_image.get_rect().height + gap2) or self.x > (
                                vehicles[self.direction][self.lane][self.index - 1].x + gap2):
                            self.y -= self.speed
            else:
                if (self.x >= self.stop or self.crossed == 1 or (current_green == 2 and current_yellow == 0)) and (
                        self.index == 0 or self.x > (
                        vehicles[self.direction][self.lane][self.index - 1].x + vehicles[self.direction][self.lane][
                    self.index - 1].current_image.get_rect().width + gap2) or (
                                vehicles[self.direction][self.lane][self.index - 1].turned == 1)):
                    self.x -= self.speed

        elif self.direction == 'up':
            if self.crossed == 0 and self.y < stop_lines[self.direction]:
                self.crossed = 1
                vehicles[self.direction]['crossed'] += 1
            if self.will_turn == 1:
                if self.crossed == 0 or self.y > mid[self.direction]['y']:
                    if (self.y >= self.stop or (current_green == 3 and current_yellow == 0) or self.crossed == 1) and (
                            self.index == 0 or self.y > (
                            vehicles[self.direction][self.lane][self.index - 1].y + vehicles[self.direction][self.lane][
                        self.index - 1].current_image.get_rect().height + gap2) or vehicles[self.direction][self.lane][
                                self.index - 1].turned == 1):
                        self.y -= self.speed
                else:
                    if self.turned == 0:
                        self.rotate_angle += rotation_angle
                        self.current_image = pygame.transform.rotate(self.original_image, -self.rotate_angle)
                        self.x += 1
                        self.y -= 1
                        if self.rotate_angle == 90:
                            self.turned = 1
                    else:
                        if self.index == 0 or self.x < (vehicles[self.direction][self.lane][self.index - 1].x -
                                                        vehicles[self.direction][self.lane][
                                                            self.index - 1].current_image.get_rect().width - gap2) or self.y > (
                                vehicles[self.direction][self.lane][self.index - 1].y + gap2):
                            self.x += self.speed
            else:
                if (self.y >= self.stop or self.crossed == 1 or (current_green == 3 and current_yellow == 0)) and (
                        self.index == 0 or self.y > (
                        vehicles[self.direction][self.lane][self.index - 1].y + vehicles[self.direction][self.lane][
                    self.index - 1].current_image.get_rect().height + gap2) or (
                                vehicles[self.direction][self.lane][self.index - 1].turned == 1)):
                    self.y -= self.speed


# Initialization of signals with default values
def initialize():
    ts1 = TrafficSignal(0, default_yellow, default_green, default_minimum, default_maximum)
    signals.append(ts1)
    ts2 = TrafficSignal(ts1.red + ts1.yellow + ts1.green, default_yellow, default_green, default_minimum,
                        default_maximum)
    signals.append(ts2)
    ts3 = TrafficSignal(default_red, default_yellow, default_green, default_minimum, default_maximum)
    signals.append(ts3)
    ts4 = TrafficSignal(default_red, default_yellow, default_green, default_minimum, default_maximum)
    signals.append(ts4)
    repeat()


# Set time according to formula
def set_time():
    global no_of_cars, no_of_bikes, no_of_buses, no_of_trucks, no_of_rickshaws, no_of_lanes
    global car_time, bus_time, truck_time, rickshaw_time, bike_time
    os.system(f"say detecting vehicles, {direction_numbers[(current_green + 1) % no_of_signals]}")

    no_of_cars, no_of_buses, no_of_trucks, no_of_rickshaws, no_of_bikes = 0, 0, 0, 0, 0
    for j in range(len(vehicles[direction_numbers[next_green]][0])):
        vehicle = vehicles[direction_numbers[next_green]][0][j]
        if vehicle.crossed == 0:
            vehicle_class = vehicle.vehicle_class
            no_of_bikes += 1

    for i in range(1, 3):
        for j in range(len(vehicles[direction_numbers[next_green]][i])):
            vehicle = vehicles[direction_numbers[next_green]][i][j]
            if vehicle.crossed == 0:
                vehicle_class = vehicle.vehicle_class
                if vehicle_class == 'car':
                    no_of_cars += 1
                elif vehicle_class == 'bus':
                    no_of_buses += 1
                elif vehicle_class == 'truck':
                    no_of_trucks += 1
                elif vehicle_class == 'rickshaw':
                    no_of_rickshaws += 1

    green_time = math.ceil(((no_of_cars * car_time) + (no_of_rickshaws * rickshaw_time) + (no_of_buses * bus_time) +
                            (no_of_trucks * truck_time) + (no_of_bikes * bike_time)) / (no_of_lanes + 1))

    print('Green Time: ', green_time)
    if green_time < default_minimum:
        green_time = default_minimum
    elif green_time > default_maximum:
        green_time = default_maximum

    signals[(current_green + 1) % no_of_signals].green = green_time


def repeat():
    global current_green, current_yellow, next_green
    while signals[current_green].green > 0:
        print_status()
        update_values()
        if signals[(current_green + 1) % no_of_signals].red == detection_time:
            thread = threading.Thread(name="detection", target=set_time, args=())
            thread.daemon = True
            thread.start()
        time.sleep(1)

    current_yellow = 1
    vehicle_count_texts[current_green] = "0"

    for i in range(0, 3):
        stops[direction_numbers[current_green]][i] = default_stop[direction_numbers[current_green]]
        for vehicle in vehicles[direction_numbers[current_green]][i]:
            vehicle.stop = default_stop[direction_numbers[current_green]]

    while signals[current_green].yellow > 0:
        print_status()
        update_values()
        time.sleep(1)

    current_yellow = 0

    signals[current_green].green = default_green
    signals[current_green].yellow = default_yellow
    signals[current_green].red = default_red

    current_green = next_green
    next_green = (current_green + 1) % no_of_signals
    signals[next_green].red = signals[current_green].yellow + signals[current_green].green
    repeat()


# Print the signal timers on cmd
def print_status():
    for i in range(0, no_of_signals):
        if i == current_green:
            if current_yellow == 0:
                print(f" GREEN TS {i + 1} -> r: {signals[i].red} y: {signals[i].yellow} g: {signals[i].green}")
            else:
                print(f"YELLOW TS {i + 1} -> r: {signals[i].red} y: {signals[i].yellow} g: {signals[i].green}")
        else:
            print(f"   RED TS {i + 1} -> r: {signals[i].red} y: {signals[i].yellow} g: {signals[i].green}")
    print()


# Update values of the signal timers after every second
def update_values():
    for i in range(0, no_of_signals):
        if i == current_green:
            if current_yellow == 0:
                signals[i].green -= 1
                signals[i].total_green_time += 1
            else:
                signals[i].yellow -= 1
        else:
            signals[i].red -= 1


# Generating vehicles in the simulation
def generate_vehicles():
    while True:
        vehicle_type = random.randint(0, 4)
        if vehicle_type == 4:
            lane_number = 0
        else:
            lane_number = random.randint(0, 1) + 1

        will_turn = 0
        if lane_number == 2:
            temp = random.randint(0, 4)
            if temp <= 2:
                will_turn = 1

        temp = random.randint(0, 999)
        direction_number = 0
        a = [400, 800, 900, 1000]
        if temp < a[0]:
            direction_number = 0
        elif temp < a[1]:
            direction_number = 1
        elif temp < a[2]:
            direction_number = 2
        elif temp < a[3]:
            direction_number = 3

        Vehicle(lane_number, vehicle_types[vehicle_type], direction_number, direction_numbers[direction_number],
                will_turn)
        time.sleep(0.75)


def simulation_time():
    global time_elapsed, sim_time
    while True:
        time_elapsed += 1
        time.sleep(1)
        if time_elapsed == sim_time:
            total_vehicles = 0
            print('Lane-wise Vehicle Counts')
            for i in range(no_of_signals):
                print(f'Lane {i + 1}: {vehicles[direction_numbers[i]]["crossed"]}')
                total_vehicles += vehicles[direction_numbers[i]]['crossed']
            print(f'Total vehicles passed: {total_vehicles}')
            print(f'Total time passed: {time_elapsed}')
            print(f'No. of vehicles passed per unit time: {float(total_vehicles) / float(time_elapsed)}')
            os._exit(1)


class Main:
    thread4 = threading.Thread(name="simulationTime", target=simulation_time, args=())
    thread4.daemon = True
    thread4.start()

    thread2 = threading.Thread(name="initialization", target=initialize, args=())
    thread2.daemon = True
    thread2.start()

    # Colours
    black = (0, 0, 0)
    white = (255, 255, 255)

    # Screensize
    screen_width = 1400
    screen_height = 800
    screen_size = (screen_width, screen_height)

    # Setting background image i.e. image of intersection
    background = pygame.image.load('images/mod_int.png')

    screen = pygame.display.set_mode(screen_size)
    pygame.display.set_caption("SIMULATION")

    # Loading signal images and font
    red_signal = pygame.image.load('images/signals/red.png')
    yellow_signal = pygame.image.load('images/signals/yellow.png')
    green_signal = pygame.image.load('images/signals/green.png')
    font = pygame.font.Font(None, 30)

    thread3 = threading.Thread(name="generateVehicles", target=generate_vehicles, args=())
    thread3.daemon = True
    thread3.start()

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                sys.exit()

        screen.blit(background, (0, 0))  # display background in simulation
        for i in range(0,
                       no_of_signals):  # display signal and set timer according to current status: green, yellow, or red
            if i == current_green:
                if current_yellow == 1:
                    if signals[i].yellow == 0:
                        signals[i].signal_text = "STOP"
                    else:
                        signals[i].signal_text = str(signals[i].yellow)
                    screen.blit(yellow_signal, signal_coords[i])
                else:
                    if signals[i].green == 0:
                        signals[i].signal_text = "SLOW"
                    else:
                        signals[i].signal_text = str(signals[i].green)
                    screen.blit(green_signal, signal_coords[i])
            else:
                if signals[i].red <= 10:
                    if signals[i].red == 0:
                        signals[i].signal_text = "GO"
                    else:
                        signals[i].signal_text = str(signals[i].red)
                else:
                    signals[i].signal_text = "---"
                screen.blit(red_signal, signal_coords[i])

        signal_texts = ["", "", "", ""]

        # display signal timer and vehicle count
        for i in range(0, no_of_signals):
            signal_texts[i] = font.render(str(signals[i].signal_text), True, white, black)
            screen.blit(signal_texts[i], signal_timer_coords[i])
            display_text = vehicles[direction_numbers[i]]['crossed']
            vehicle_count_texts[i] = font.render(str(display_text), True, black, white)
            screen.blit(vehicle_count_texts[i], vehicle_count_coords[i])

        time_elapsed_text = font.render(f"Time Elapsed: {str(time_elapsed)}", True, black, white)
        screen.blit(time_elapsed_text, (1100, 50))

        # display the vehicles
        for vehicle in simulation:
            screen.blit(vehicle.current_image, [vehicle.x, vehicle.y])
            vehicle.move()
        pygame.display.update()


Main()