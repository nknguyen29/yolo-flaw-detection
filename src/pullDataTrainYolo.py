from trainyolo.client import Client, Project

# You can find your API Key under your avatar, at the top right
APIKEY = "2b5f4c9291ef5bf6dbbe3147dbc0a4720e60b081"
client = Client(APIKEY)

# get project
name = 'psycle-yolo'
# name = 'psycle-yolo-v2'
owner = 'KoroSao'

project = Project.get_by_name(client, name, owner)

# export
export_path = './data/'
export_format = 'yolov8'
project_path = project.pull(location=export_path, format=export_format)