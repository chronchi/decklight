-- ADR 0013 witness fixture: condition forces a script read that the immutable C reader cannot
-- serve. The public bit must be false with the diagnostic flag set, never a plain false.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_SINGLE)
	e:SetCode(EFFECT_PUBLIC)
	e:SetCondition(s.cond)
	c:RegisterEffect(e)
end
function s.cond(e)
	if PW_ARMED then Duel.LoadScript("pw_missing.lua") end
	return false
end
