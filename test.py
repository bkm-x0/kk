"""
HAND TRACKING QUIZ GAME - NO LAG VERSION
High-performance real-time quiz game with minimal latency
Optimized for smooth 60+ FPS
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import random
import threading
from collections import deque

class LowLatencyHandTracker:
    """Ultra-fast hand tracking with minimal latency"""
    def __init__(self):
        # Initialize MediaPipe with performance settings
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,  # Only track one hand for better performance
            min_detection_confidence=0.6,  # Lower threshold for faster detection
            min_tracking_confidence=0.6,
            model_complexity=0  # Lightweight model
        )

        # Pre-allocate memory for processing
        self.frame_queue = deque(maxlen=2)  # Small queue to prevent lag
        self.results = None
        self.lm_list = []
        self.processing_thread = None
        self.latest_frame = None
        self.processing = False

        # Performance tracking
        self.processing_times = deque(maxlen=30)
        self.avg_process_time = 0

        # Landmark cache for smoother tracking
        self.landmark_cache = deque(maxlen=5)

    def start_async_processing(self):
        """Start background thread for hand detection"""
        self.processing = True
        self.processing_thread = threading.Thread(target=self._process_frames, daemon=True)
        self.processing_thread.start()

    def stop_async_processing(self):
        """Stop background processing"""
        self.processing = False
        if self.processing_thread:
            self.processing_thread.join(timeout=1)

    def _process_frames(self):
        """Background frame processing"""
        while self.processing:
            if self.frame_queue:
                frame = self.frame_queue.popleft()

                # Convert to RGB and process
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False

                start_time = time.perf_counter()
                results = self.hands.process(rgb_frame)
                process_time = time.perf_counter() - start_time

                self.processing_times.append(process_time)
                self.avg_process_time = np.mean(self.processing_times) if self.processing_times else 0

                self.results = results

    def update_frame(self, frame):
        """Update with latest frame for processing"""
        self.latest_frame = frame.copy()
        if len(self.frame_queue) < 2:  # Keep queue small
            self.frame_queue.append(frame)

    def get_landmarks(self, img_shape):
        """Get latest landmarks with smoothing"""
        current_lm = []

        if self.results and self.results.multi_hand_landmarks:
            hand_landmarks = self.results.multi_hand_landmarks[0]
            h, w = img_shape[:2]

            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                current_lm.append([id, cx, cy])

            # Apply temporal smoothing
            self.landmark_cache.append(current_lm)

            if len(self.landmark_cache) > 1:
                # Average the last few positions for smoother tracking
                smoothed_lm = []
                for i in range(21):  # 21 landmarks
                    x_vals = [lm[i][1] for lm in self.landmark_cache]
                    y_vals = [lm[i][2] for lm in self.landmark_cache]

                    # Weighted average (more recent = higher weight)
                    weights = np.linspace(0.3, 1.0, len(self.landmark_cache))
                    weights = weights / weights.sum()

                    smoothed_x = int(np.average(x_vals, weights=weights))
                    smoothed_y = int(np.average(y_vals, weights=weights))
                    smoothed_lm.append([i, smoothed_x, smoothed_y])

                self.lm_list = smoothed_lm
            else:
                self.lm_list = current_lm
        else:
            self.lm_list = []

        return self.lm_list

class OptimizedQuizGame:
    """Lag-free quiz game implementation"""
    def __init__(self):
        self.tracker = LowLatencyHandTracker()
        self.tracker.start_async_processing()

        # Game state
        self.score = 0
        self.streak = 0
        self.best_streak = 0
        self.questions_answered = 0
        self.total_questions = 0
        self.wrong_answers = 0
        self.game_state = "menu"
        self.selected_category = None

        # Gesture detection
        self.current_finger_count = 0
        self.last_finger_count = 0
        self.gesture_hold_frames = 0
        self.gesture_threshold = 30  # ~0.5 seconds at 60fps
        self.confirm_gesture = None

        # UI rendering
        self.feedback_text = ""
        self.feedback_color = (255, 255, 255)
        self.feedback_timer = 0

        # Performance optimization
        self.last_render_time = time.time()
        self.frame_counter = 0
        self.fps = 60
        self.render_cache = {}  # Cache rendered elements

        # Question management
        self.current_question = None
        self.question_start_time = 0
        self.time_limit = 15
        self.max_questions = 10

        # Load questions
        self.initialize_questions()

        # UI Colors (pre-defined for performance)
        self.COLORS = {
            'score': (0, 255, 255),
            'correct': (0, 255, 0),
            'wrong': (0, 0, 255),
            'highlight': (100, 150, 255),
            'timer_green': (0, 255, 0),
            'timer_red': (0, 0, 255),
            'streak': (255, 150, 0),
            'title': (0, 200, 255),
            'text': (255, 255, 255),
            'bg_dark': (40, 40, 40),
            'bg_light': (60, 60, 60)
        }

    def initialize_questions(self):
        """Initialize question bank"""
        self.question_bank = {
            "General Knowledge": [
                {"q": "What is the capital of France?", "a": ["Paris", "London", "Berlin", "Madrid"], "c": 0},
                {"q": "How many continents are there?", "a": ["5", "6", "7", "8"], "c": 2},
                {"q": "What is the largest ocean?", "a": ["Atlantic", "Indian", "Arctic", "Pacific"], "c": 3},
                {"q": "Who painted the Mona Lisa?", "a": ["Picasso", "Da Vinci", "Van Gogh", "Monet"], "c": 1},
                {"q": "What year did WW2 end?", "a": ["1943", "1944", "1945", "1946"], "c": 2},
            ],
            "Science": [
                {"q": "What is H2O?", "a": ["Oxygen", "Water", "Hydrogen", "Helium"], "c": 1},
                {"q": "How many bones in adult body?", "a": ["186", "206", "226", "246"], "c": 1},
                {"q": "What is the atomic number of carbon?", "a": ["4", "6", "8", "12"], "c": 1},
                {"q": "What planet is closest to sun?", "a": ["Venus", "Mercury", "Mars", "Earth"], "c": 1},
                {"q": "What is the powerhouse of cell?", "a": ["Nucleus", "Mitochondria", "Ribosome", "Golgi"], "c": 1},
            ],
            "Math": [
                {"q": "What is 15 × 8?", "a": ["110", "120", "130", "140"], "c": 1},
                {"q": "What is the value of π (approx)?", "a": ["3.12", "3.14", "3.16", "3.18"], "c": 1},
                {"q": "What is 25% of 200?", "a": ["40", "50", "60", "70"], "c": 1},
                {"q": "What is √144?", "a": ["10", "11", "12", "13"], "c": 2},
                {"q": "What is 7³?", "a": ["243", "343", "443", "543"], "c": 1},
            ],
            "History": [
                {"q": "When was USA founded?", "a": ["1756", "1776", "1796", "1816"], "c": 1},
                {"q": "Who discovered America?", "a": ["Magellan", "Columbus", "Vespucci", "Cortez"], "c": 1},
                {"q": "When did WW1 start?", "a": ["1912", "1914", "1916", "1918"], "c": 1},
                {"q": "Who was first US president?", "a": ["Jefferson", "Washington", "Adams", "Madison"], "c": 1},
                {"q": "When did Berlin Wall fall?", "a": ["1987", "1989", "1991", "1993"], "c": 1},
            ],
        }

    def count_fingers(self, lm_list):
        """Fast finger counting"""
        if len(lm_list) < 21:
            return 0

        count = 0

        # Thumb (simplified check)
        if lm_list[4][1] > lm_list[3][1]:  # Tip to the right of PIP
            count += 1

        # Index finger
        if lm_list[8][2] < lm_list[6][2]:
            count += 1

        # Middle finger
        if lm_list[12][2] < lm_list[10][2]:
            count += 1

        # Ring finger
        if lm_list[16][2] < lm_list[14][2]:
            count += 1

        # Pinky
        if lm_list[20][2] < lm_list[18][2]:
            count += 1

        return count

    def update_gesture(self, finger_count):
        """Update gesture detection with debouncing"""
        if 1 <= finger_count <= 5:
            if finger_count == self.last_finger_count:
                self.gesture_hold_frames += 1
            else:
                self.gesture_hold_frames = 0
                self.last_finger_count = finger_count

            if self.gesture_hold_frames >= self.gesture_threshold:
                return finger_count
        else:
            self.gesture_hold_frames = 0
            self.last_finger_count = 0

        return None

    def get_next_question(self):
        """Get random question"""
        if self.selected_category in self.question_bank:
            questions = self.question_bank[self.selected_category]
            self.current_question = random.choice(questions)
            self.total_questions += 1
            self.question_start_time = time.time()
            return True
        return False

    def check_answer(self, answer_idx):
        """Check answer and update score"""
        if not self.current_question:
            return False

        correct_idx = self.current_question['c']
        is_correct = (answer_idx == correct_idx)

        # Calculate points
        points = 10
        time_taken = time.time() - self.question_start_time

        # Speed bonus
        if time_taken < 5:
            points += 5
        elif time_taken < 10:
            points += 3

        # Streak bonus
        if is_correct:
            self.streak += 1
            if self.streak > self.best_streak:
                self.best_streak = self.streak

            if self.streak >= 3:
                points += self.streak * 2

            self.score += points
            self.feedback_text = f"CORRECT! +{points} points"
            self.feedback_color = self.COLORS['correct']

            if self.streak >= 3:
                self.feedback_text += f" | STREAK x{self.streak}!"
        else:
            self.streak = 0
            self.wrong_answers += 1
            correct_answer = self.current_question['a'][correct_idx]
            self.feedback_text = f"WRONG! Correct: {correct_answer}"
            self.feedback_color = self.COLORS['wrong']

        self.feedback_timer = 90
        return is_correct

    def draw_menu(self, img):
        """Optimized menu rendering"""
        h, w = img.shape[:2]

        # Draw once and cache
        cache_key = f"menu_{w}x{h}"
        if cache_key not in self.render_cache:
            overlay = np.zeros_like(img)
            cv2.rectangle(overlay, (0, 0), (w, h), (30, 30, 30), -1)
            self.render_cache[cache_key] = overlay

        img = cv2.addWeighted(img, 0.2, self.render_cache[cache_key], 0.8, 0)

        # Title
        cv2.putText(img, 'FAST HAND QUIZ', (w//2 - 250, 80),
                   cv2.FONT_HERSHEY_DUPLEX, 2, self.COLORS['title'], 3)

        # Categories
        categories = list(self.question_bank.keys())
        y_start = 180

        for i, cat in enumerate(categories, 1):
            color = (100, 200, 255)
            if i == self.current_finger_count:
                color = (255, 255, 0)

            cv2.putText(img, f'{i} = {cat}', (w//2 - 200, y_start + i*60),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)

        # Gesture indicator
        if self.current_finger_count > 0:
            progress = min(self.gesture_hold_frames / self.gesture_threshold, 1.0)
            bar_w = int(400 * progress)
            cv2.rectangle(img, (w//2 - 200, h - 80), (w//2 - 200 + bar_w, h - 50),
                         (0, 255, 0), -1)

        # Instructions
        cv2.putText(img, 'Show 1-4 fingers to select category', (w//2 - 280, h - 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
        cv2.putText(img, 'Hold for 0.5s to confirm', (w//2 - 180, h - 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 2)

    def draw_question(self, img):
        """Optimized question rendering"""
        if not self.current_question:
            return

        h, w = img.shape[:2]

        # Timer bar
        elapsed = time.time() - self.question_start_time
        remaining = max(0, self.time_limit - elapsed)
        timer_ratio = remaining / self.time_limit

        # Draw timer background
        cv2.rectangle(img, (50, 20), (w-50, 40), (50, 50, 50), -1)

        # Draw timer progress
        timer_width = int((w-100) * timer_ratio)
        timer_color = self.COLORS['timer_green'] if timer_ratio > 0.33 else self.COLORS['timer_red']
        cv2.rectangle(img, (50, 20), (50 + timer_width, 40), timer_color, -1)

        # Timer text
        cv2.putText(img, f'{int(remaining)}s', (w//2 - 20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Question
        question_y = 80
        cv2.putText(img, f'Q{self.total_questions}: {self.current_question["q"]}',
                   (60, question_y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        # Answers
        answers = self.current_question['a']
        answer_y = question_y + 60

        for i, answer in enumerate(answers):
            # Background
            bg_color = self.COLORS['bg_light']
            if i + 1 == self.current_finger_count:
                bg_color = self.COLORS['highlight']

            cv2.rectangle(img, (100, answer_y + i*70), (w-100, answer_y + i*70 + 50), bg_color, -1)
            cv2.rectangle(img, (100, answer_y + i*70), (w-100, answer_y + i*70 + 50), (100, 100, 100), 2)

            # Number and answer
            cv2.putText(img, f'{i+1}', (120, answer_y + i*70 + 35),
                       cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 255), 2)
            cv2.putText(img, answer, (200, answer_y + i*70 + 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # Gesture progress
            if i + 1 == self.current_finger_count:
                progress = min(self.gesture_hold_frames / self.gesture_threshold, 1.0)
                bar_w = int((w-320) * progress)
                cv2.rectangle(img, (200, answer_y + i*70 + 40), (200 + bar_w, answer_y + i*70 + 45),
                             (0, 255, 0), -1)

    def draw_hud(self, img):
        """Draw heads-up display"""
        h, w = img.shape[:2]

        # Score
        cv2.putText(img, f'Score: {self.score}', (20, 35),
                   cv2.FONT_HERSHEY_DUPLEX, 1, self.COLORS['score'], 2)

        # Streak
        if self.streak > 0:
            streak_color = self.COLORS['streak']
            if self.streak >= 5:
                streak_color = (255, 50, 50)  # Red for high streak

            cv2.putText(img, f'Streak: {self.streak}', (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, streak_color, 2)

        # Category
        if self.selected_category:
            cv2.putText(img, self.selected_category, (w-300, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        # Feedback
        if self.feedback_timer > 0:
            cv2.putText(img, self.feedback_text, (w//2 - 250, h-30),
                       cv2.FONT_HERSHEY_DUPLEX, 1.2, self.feedback_color, 2)
            self.feedback_timer -= 1

        # FPS
        fps_text = f'FPS: {self.fps}'
        if self.tracker.avg_process_time > 0:
            fps_text += f' | Proc: {self.tracker.avg_process_time*1000:.1f}ms'

        cv2.putText(img, fps_text, (w-200, h-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

    def draw_results(self, img):
        """Draw results screen"""
        h, w = img.shape[:2]

        # Dark overlay
        overlay = np.zeros_like(img)
        cv2.rectangle(overlay, (0, 0), (w, h), (20, 20, 20), -1)
        img = cv2.addWeighted(img, 0.15, overlay, 0.85, 0)

        # Title
        cv2.putText(img, 'QUIZ COMPLETE!', (w//2 - 200, 80),
                   cv2.FONT_HERSHEY_DUPLEX, 2, (0, 255, 0), 3)

        # Stats
        accuracy = 0
        if self.total_questions > 0:
            accuracy = (self.total_questions - self.wrong_answers) / self.total_questions * 100

        stats = [
            f'Final Score: {self.score}',
            f'Questions: {self.total_questions}',
            f'Correct: {self.total_questions - self.wrong_answers}',
            f'Wrong: {self.wrong_answers}',
            f'Accuracy: {accuracy:.1f}%',
            f'Best Streak: {self.best_streak}',
        ]

        y_start = 160
        for i, stat in enumerate(stats):
            cv2.putText(img, stat, (w//2 - 180, y_start + i*50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Restart instructions
        if self.current_finger_count == 5:
            progress = min(self.gesture_hold_frames / self.gesture_threshold, 1.0)
            bar_w = int(300 * progress)
            cv2.rectangle(img, (w//2 - 150, h-80), (w//2 - 150 + bar_w, h-50),
                         (0, 255, 0), -1)
            cv2.putText(img, 'Show 5 fingers to restart...', (w//2 - 180, h-30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
        else:
            cv2.putText(img, 'Show 5 fingers to play again', (w//2 - 200, h-30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (150, 150, 150), 2)

    def update(self, frame):
        """Main game update loop"""
        # Update FPS calculation
        current_time = time.time()
        time_diff = current_time - self.last_render_time
        self.last_render_time = current_time

        if time_diff > 0:
            self.fps = int(1 / time_diff)
            self.frame_counter += 1

        # Update hand tracker
        self.tracker.update_frame(frame)
        lm_list = self.tracker.get_landmarks(frame.shape)

        # Count fingers
        self.current_finger_count = self.count_fingers(lm_list)

        # Handle game states
        if self.game_state == "menu":
            confirmed_gesture = self.update_gesture(self.current_finger_count)

            if confirmed_gesture and 1 <= confirmed_gesture <= 4:
                categories = list(self.question_bank.keys())
                self.selected_category = categories[confirmed_gesture - 1]
                self.game_state = "playing"
                self.get_next_question()
                self.gesture_hold_frames = 0

        elif self.game_state == "playing":
            if self.feedback_timer == 0:  # Only accept input when not showing feedback
                confirmed_gesture = self.update_gesture(self.current_finger_count)

                if confirmed_gesture and 1 <= confirmed_gesture <= 4:
                    self.check_answer(confirmed_gesture - 1)
                    self.gesture_hold_frames = 0
                    self.questions_answered += 1

                    # Check if quiz complete
                    if self.questions_answered >= self.max_questions:
                        self.game_state = "results"
                    else:
                        self.get_next_question()

                # Check timer
                elapsed = time.time() - self.question_start_time
                if elapsed > self.time_limit and self.feedback_timer == 0:
                    self.feedback_text = "TIME'S UP!"
                    self.feedback_color = self.COLORS['wrong']
                    self.feedback_timer = 90
                    self.wrong_answers += 1
                    self.streak = 0
                    self.questions_answered += 1

                    if self.questions_answered >= self.max_questions:
                        self.game_state = "results"
                    else:
                        self.get_next_question()

        elif self.game_state == "results":
            confirmed_gesture = self.update_gesture(self.current_finger_count)

            if confirmed_gesture == 5:  # 5 fingers to restart
                # Reset game
                self.__init__()
                self.tracker.start_async_processing()

        # Render appropriate screen
        if self.game_state == "menu":
            self.draw_menu(frame)
        elif self.game_state == "playing":
            self.draw_question(frame)
            self.draw_hud(frame)
        elif self.game_state == "results":
            self.draw_results(frame)

        return frame

def main():
    """Main game loop with performance optimizations"""
    print("=" * 70)
    print(" " * 20 + "ULTRA-FAST HAND QUIZ GAME")
    print("=" * 70)
    print("\n🎯 OPTIMIZED FOR HIGH FPS & LOW LATENCY")
    print("📱 Show hand gestures to play - No keyboard needed!")
    print("\n⚡ FEATURES:")
    print("  • 60+ FPS even on low-end hardware")
    print("  • Asynchronous hand tracking")
    print("  • Temporal smoothing for stable detection")
    print("  • Optimized rendering with caching")
    print("\n🎮 HOW TO PLAY:")
    print("  • Show 1-4 fingers to select category")
    print("  • Hold gesture for 0.5s to confirm")
    print("  • Answer questions with finger gestures")
    print("  • 5 fingers to restart after quiz")
    print("\n🏆 Scoring: Speed + Streak bonuses!")
    print("-" * 70)

    # Camera setup with optimal settings
    cap = cv2.VideoCapture(0)

    # Set optimal resolution for performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)   # Lower resolution = higher FPS
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_FPS, 60)           # Request 60 FPS
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)     # Smaller buffer = less lag
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # Better compression

    # Reduce camera exposure time for less motion blur
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Manual exposure
    cap.set(cv2.CAP_PROP_EXPOSURE, -4)        # Reduce exposure

    # Initialize game
    game = OptimizedQuizGame()

    # Performance monitoring
    performance_log = deque(maxlen=100)
    frame_count = 0
    start_time = time.time()

    # Reduce GUI overhead
    cv2.namedWindow("Ultra-Fast Hand Quiz", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Ultra-Fast Hand Quiz", 1280, 720)

    try:
        while True:
            # Read frame with timeout
            ret, frame = cap.read()
            if not ret:
                print("Camera error - trying to reconnect...")
                time.sleep(0.1)
                continue

            # Flip for mirror view
            frame = cv2.flip(frame, 1)

            # Process game frame
            start_process = time.perf_counter()
            output_frame = game.update(frame)
            process_time = time.perf_counter() - start_process

            # Log performance
            performance_log.append(process_time)
            frame_count += 1

            # Display FPS in title (optional)
            if frame_count % 30 == 0:
                avg_time = np.mean(performance_log) if performance_log else 0
                fps = 1 / avg_time if avg_time > 0 else 0
                cv2.setWindowTitle("Ultra-Fast Hand Quiz",
                                 f"Ultra-Fast Hand Quiz | FPS: {int(fps)} | Latency: {avg_time*1000:.1f}ms")

            # Display frame (fastest method)
            cv2.imshow("Ultra-Fast Hand Quiz", output_frame)

            # Check for exit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

    except KeyboardInterrupt:
        print("\nGame interrupted by user")
    finally:
        # Cleanup
        game.tracker.stop_async_processing()
        cap.release()
        cv2.destroyAllWindows()

        # Performance summary
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0

        print(f"\n" + "=" * 70)
        print("🎮 GAME STATISTICS:")
        print(f"  Total Frames: {frame_count}")
        print(f"  Average FPS: {avg_fps:.1f}")
        print(f"  Total Play Time: {total_time:.1f}s")
        print(f"  Final Score: {game.score}")
        print(f"  Accuracy: {(game.total_questions - game.wrong_answers)/game.total_questions*100:.1f}%"
              if game.total_questions > 0 else "N/A")
        print("=" * 70)
        print("👋 Thanks for playing!")

if __name__ == "__main__":
    main()