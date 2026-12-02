# RoboTwin 2.0: all 50 tasks

The tested program for every one of the 50 tasks of [RoboTwin 2.0](https://robotwin-platform.github.io/). For each
task, the coding agent wrote three programs independently from the same 50 expert demonstrations and the same prompt.
The program chosen with validation rollouts on five seeds, which do not overlap with the test seeds, was tested on the
100 standard test scenes without any further code change. That program is in `robotwin/<task>/policy/`. Success rates
are reported in the paper.

The programs use only the head-camera RGB image and the measured end-effector state, and no neural network. All use NumPy and OpenCV, and 20 also use SciPy.
Each task page lists the size of its runtime code.

## Interface

* Observation at every decision: the head-camera RGB image (320×240) and the measured RAW16 end-effector state
  from RoboTwin's `observation["endpose"]` (`left_endpose`, `left_gripper`, `right_endpose`, `right_gripper`).
  No object poses, depth, segmentation or task flags.
* Output: 16 absolute end-effector targets per decision, RAW16 rows
  `[left x, y, z, qw, qx, qy, qz, gripper, right x, y, z, qw, qx, qy, qz, gripper]`. All 16 are executed, then the
  policy observes again.
* Load a program with [`scripts/pcp_runtime.py`](../scripts/pcp_runtime.py);
  `python scripts/run_policy.py robotwin/<task>/policy` checks that it loads and answers.

## All tasks

| Task | Runtime code | Program |
| --- | :---: | --- |
| [Adjust Bottle](adjust_bottle) | 622 lines | [`policy.py`](adjust_bottle/policy/policy.py) |
| [Beat Block Hammer](beat_block_hammer) | 212 lines | [`policy.py`](beat_block_hammer/policy/policy.py) |
| [Blocks Ranking RGB](blocks_ranking_rgb) | 260 lines | [`policy.py`](blocks_ranking_rgb/policy/policy.py) |
| [Blocks Ranking Size](blocks_ranking_size) | 365 lines | [`policy.py`](blocks_ranking_size/policy/policy.py) |
| [Click Alarmclock](click_alarmclock) | 231 lines | [`policy.py`](click_alarmclock/policy/policy.py) |
| [Click Bell](click_bell) | 230 lines | [`policy.py`](click_bell/policy/policy.py) |
| [Dump Bin Bigbin](dump_bin_bigbin) | 281 lines | [`policy.py`](dump_bin_bigbin/policy/policy.py) |
| [Grab Roller](grab_roller) | 324 lines | [`policy.py`](grab_roller/policy/policy.py) |
| [Handover Block](handover_block) | 317 lines | [`policy.py`](handover_block/policy/policy.py) |
| [Handover Mic](handover_mic) | 322 lines | [`policy.py`](handover_mic/policy/policy.py) |
| [Hanging Mug](hanging_mug) | 452 lines | [`policy.py`](hanging_mug/policy/policy.py) |
| [Lift Pot](lift_pot) | 237 lines | [`policy.py`](lift_pot/policy/policy.py) |
| [Move Can Pot](move_can_pot) | 201 lines | [`policy.py`](move_can_pot/policy/policy.py) |
| [Move Pillbottle Pad](move_pillbottle_pad) | 281 lines | [`policy.py`](move_pillbottle_pad/policy/policy.py) |
| [Move Playingcard Away](move_playingcard_away) | 316 lines | [`policy.py`](move_playingcard_away/policy/policy.py) |
| [Move Stapler Pad](move_stapler_pad) | 336 lines | [`policy.py`](move_stapler_pad/policy/policy.py) |
| [Open Laptop](open_laptop) | 351 lines | [`policy.py`](open_laptop/policy/policy.py) |
| [Open Microwave](open_microwave) | 253 lines | [`policy.py`](open_microwave/policy/policy.py) |
| [Pick Diverse Bottles](pick_diverse_bottles) | 315 lines | [`policy.py`](pick_diverse_bottles/policy/policy.py) |
| [Pick Dual Bottles](pick_dual_bottles) | 238 lines | [`policy.py`](pick_dual_bottles/policy/policy.py) |
| [Place A2B Left](place_a2b_left) | 280 lines | [`policy.py`](place_a2b_left/policy/policy.py) |
| [Place A2B Right](place_a2b_right) | 401 lines | [`policy.py`](place_a2b_right/policy/policy.py) |
| [Place Bread Basket](place_bread_basket) | 401 lines | [`policy.py`](place_bread_basket/policy/policy.py) |
| [Place Bread Skillet](place_bread_skillet) | 432 lines | [`policy.py`](place_bread_skillet/policy/policy.py) |
| [Place Burger Fries](place_burger_fries) | 420 lines | [`policy.py`](place_burger_fries/policy/policy.py) |
| [Place Can Basket](place_can_basket) | 340 lines | [`policy.py`](place_can_basket/policy/policy.py) |
| [Place Cans Plasticbox](place_cans_plasticbox) | 218 lines | [`policy.py`](place_cans_plasticbox/policy/policy.py) |
| [Place Container Plate](place_container_plate) | 191 lines | [`policy.py`](place_container_plate/policy/policy.py) |
| [Place Dual Shoes](place_dual_shoes) | 426 lines | [`policy.py`](place_dual_shoes/policy/policy.py) |
| [Place Empty Cup](place_empty_cup) | 277 lines | [`policy.py`](place_empty_cup/policy/policy.py) |
| [Place Fan](place_fan) | 233 lines | [`policy.py`](place_fan/policy/policy.py) |
| [Place Mouse Pad](place_mouse_pad) | 447 lines | [`policy.py`](place_mouse_pad/policy/policy.py) |
| [Place Object Basket](place_object_basket) | 260 lines | [`policy.py`](place_object_basket/policy/policy.py) |
| [Place Object Scale](place_object_scale) | 405 lines | [`policy.py`](place_object_scale/policy/policy.py) |
| [Place Object Stand](place_object_stand) | 231 lines | [`policy.py`](place_object_stand/policy/policy.py) |
| [Place Phone Stand](place_phone_stand) | 438 lines | [`policy.py`](place_phone_stand/policy/policy.py) |
| [Place Shoe](place_shoe) | 255 lines | [`policy.py`](place_shoe/policy/policy.py) |
| [Press Stapler](press_stapler) | 278 lines | [`policy.py`](press_stapler/policy/policy.py) |
| [Put Bottles Dustbin](put_bottles_dustbin) | 464 lines | [`policy.py`](put_bottles_dustbin/policy/policy.py) |
| [Put Object Cabinet](put_object_cabinet) | 363 lines | [`policy.py`](put_object_cabinet/policy/policy.py) |
| [Rotate QRcode](rotate_qrcode) | 370 lines | [`policy.py`](rotate_qrcode/policy/policy.py) |
| [Scan Object](scan_object) | 293 lines | [`policy.py`](scan_object/policy/policy.py) |
| [Shake Bottle](shake_bottle) | 265 lines | [`policy.py`](shake_bottle/policy/policy.py) |
| [Shake Bottle Horizontally](shake_bottle_horizontally) | 489 lines | [`policy.py`](shake_bottle_horizontally/policy/policy.py) |
| [Stack Blocks Three](stack_blocks_three) | 314 lines | [`policy.py`](stack_blocks_three/policy/policy.py) |
| [Stack Blocks Two](stack_blocks_two) | 327 lines | [`policy.py`](stack_blocks_two/policy/policy.py) |
| [Stack Bowls Three](stack_bowls_three) | 445 lines | [`policy.py`](stack_bowls_three/policy/policy.py) |
| [Stack Bowls Two](stack_bowls_two) | 338 lines | [`policy.py`](stack_bowls_two/policy/policy.py) |
| [Stamp Seal](stamp_seal) | 211 lines | [`policy.py`](stamp_seal/policy/policy.py) |
| [Turn Switch](turn_switch) | 884 lines | [`policy.py`](turn_switch/policy/policy.py) |
