# template substitution
# ex) python temp.py uis_div.temp.sp uis_div.sp '{"end_time": "300u"}'


from string import Template
from os import path
import io
import sys
import json


def temp(from_f, to_f, subst):
    with open(from_f) as inputf:
        t = Template(inputf.read())

    outs = t.substitute(subst)

    with open(to_f, 'w') as outf:
        outf.write(outs)

if __name__ == '__main__':
    from_f = sys.argv[1]
    to_f = sys.argv[2]
    subst_json = sys.argv[3]

    subst = json.loads(subst_json)

    #subst = {
    #    'end_time': '500u'
    #}
    temp(from_f, to_f, subst)
