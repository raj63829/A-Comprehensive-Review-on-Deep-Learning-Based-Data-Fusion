from django import template
register = template.Library()

@register.filter
def get_item(d, key):
    return d.get(key)

@register.filter
def attr(obj, name):
    return getattr(obj, name, '')

@register.filter
def metrics_list(run):
    return [
        ('Accuracy',  run.accuracy,  '#58a6ff'),
        ('Precision', run.precision, '#3fb950'),
        ('Recall',    run.recall,    '#f78166'),
        ('F1-Score',  run.f1_score,  '#d2a8ff'),
    ]
