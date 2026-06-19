import synapseclient
import synapseutils
import os

syn = synapseclient.Synapse()
syn.login(authToken=os.environ["SYNAPSE_TOKEN"])
script_dir = os.path.dirname(os.path.abspath(__file__))
files = synapseutils.syncFromSynapse(syn, 'syn55052683', path=script_dir)
 