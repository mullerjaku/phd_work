import numpy as np
from json_class import GoalManager


json_manager = GoalManager("/home/citic_gii/my_intrinsic_motivation/data/Data.json")
selected_goal = [0.11330867260907726, 0.004770517765736881, 0.005677470799527993, 0.2901871825059032, 0.298195484380574, 1.0, 0.0, 1.0]
perception_for_goal_, paths_for_goal_, competence_for_goal_, delta_competences_for_goal_ = json_manager.collect_similar_goals(selected_goal)

temp_trained = np.array([
    [0.17557796964314196, 0.13584594053674737, 0.2899147892942663, 0.005077697935751729, 0.41172773760265075, 0.0, 0.0, 1.0],
    [0.13845551812425064, 0.0005906902571753295, 0.24785478265029778, 0.13589373925899978, 0.4638780044844877, 1.0, 0.0, 1.0],
    [0.17915466204499775, 0.0017980097788986304, 0.2941416562583621, 0.002757952650880884, 0.4181663622211466, 1.0, 0.0, 1.0],
    #[0.11330867260907726, 0.004770517765736881, 0.005677470799527993, 0.2901871825059032, 0.298195484380574, 1.0, 0.0, 1.0],
    [0.12036290730501152, 0.007624218273450039, 0.002217019185596519, 0.29647652800397584, 0.29349177904254453, 0.0, 0.0, 1.0],
    [0.0034151955124694664, 0.012996286574703158, 0.005901720442817913, 0.2899727215046057, 0.2982901105256259, 1.0, 0.0, 1.0],
    [0.0034151955124694664, 0.009531435426912782, 0.006569916662639513, 0.2913794739056378, 0.2887786956073697, 1.0, 0.0, 1.0],
    [0.18092009701933712, 0.29662748005569856, 0.3001996346288595, 0.4195568975351388, 0.005859319107531016, 0.0, 1.0, 1.0]
])

# pos_goals = []

# for goal in temp_trained:
#     found_in_all = True
#     for path_idx, path in enumerate(perception_for_goal_):
#         found_in_this_path = False
#         for point in path:
#             point = np.array(point)
#             position_point = np.where(point < 0.006)[0]
#             position_goal = np.where(goal < 0.006)[0]
#             if np.array_equal(position_goal, position_point):
#                 found_in_this_path = True
#                 break
#         if not found_in_this_path:
#             found_in_all = False
#             break
#     if found_in_all:
#         pos_goals.append(goal)

# for g in pos_goals:
#     print(f"Goal {g}")

# new_goals = [g for g in pos_goals]  # vytvoření listu místo np.array
# for path in perception_for_goal_:
#     for point in path:
#         point = np.array(point)
#         position_point = np.where(point < 0.006)[0]
#         for goal in pos_goals:
#             position_goal = np.where(goal < 0.006)[0]
#             if np.array_equal(position_goal, position_point):
#                 for i, g in enumerate(new_goals):
#                     if np.array_equal(g, goal):
#                         new_goals.pop(i)
#                         new_goals.append(goal)
#                         break

# pos_goals = np.array(new_goals)
# print(len(pos_goals))
# prvni = pos_goals[0]
# print(prvni)



first_path = perception_for_goal_[0]
pos_sub_goals = []
sub_goal = None
for point in first_path:
    point = np.array(point)
    position_point = np.where(point < 0.006)[0]
    for goal in temp_trained:
        position_goal = np.where(goal < 0.006)[0]
        if np.array_equal(position_goal, position_point):
            pos_sub_goals.append(goal)

pos_sub_goals = np.array(pos_sub_goals)
if pos_sub_goals.ndim == 1:
    sub_goal_test = pos_sub_goals
    for path in perception_for_goal_:
        found_in_all = True 
        for point in path:
            found = False
            point = np.array(point)
            position_point = np.where(point < 0.006)[0]
            position_goal = np.where(sub_goal_test < 0.006)[0]
            if np.array_equal(position_goal, position_point):
                found = True
                break
        if not found:
            found_in_all = False
            break
    if found_in_all:
        sub_goal = pos_sub_goals

else:
    sub_goal_test = pos_sub_goals[::-1]
    for sub_goal in sub_goal_test:
        found_in_all = True 
        for path in perception_for_goal_:
            found = False
            for point in path:
                point = np.array(point)
                position_point = np.where(point < 0.006)[0]
                position_goal = np.where(sub_goal < 0.006)[0]
                if np.array_equal(position_goal, position_point):
                    found = True
                    break
            if not found:
                found_in_all = False
                break
        if found_in_all:
            break

print(f"Subgoal: {sub_goal}")

